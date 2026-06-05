import { existsSync } from "node:fs";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI, ExtensionContext, SessionEntry } from "@mariozechner/pi-coding-agent";

type GoalStatus = "running" | "verifying" | "recovering" | "completed" | "failed" | "stopped";
type RecoveryStage = "none" | "compacting" | "post_compact" | "fresh" | "failed";

type UGoalState = {
	version: 1;
	active: boolean;
	goalId: string;
	goal: string;
	status: GoalStatus;
	startedAt: number;
	updatedAt: number;
	continuationCount: number;
	compactAttempts: number;
	freshRunAttempts: number;
	recoveryStage: RecoveryStage;
	freshContextActive: boolean;
	freshContextSince?: number;
	freshCarryOver?: string;
	lastFailure?: string;
	lastVerifierFeedback?: string;
	lastVerifierConfidence?: number;
	lastVerifierAt?: number;
};

type VerificationResult = {
	complete: boolean;
	confidence: number;
	reason: string;
	remainingWork: string;
	nextInstruction: string;
	raw: string;
};

type AssistantLike = {
	role: "assistant";
	content?: unknown;
	stopReason?: string;
	errorMessage?: string;
	provider?: string;
	model?: string;
	timestamp?: number;
};

const STATE_ENTRY = "ugoal-state";
const EVENT_ENTRY = "ugoal-event";
const STATUS_KEY = "ugoal";
const DEFAULT_COMPACT_PERCENT = 70;
const DEFAULT_MAX_CONTINUATIONS = 50;
const DEFAULT_MAX_FRESH_RUNS = 1;
const VERIFY_TIMEOUT_MS = 20 * 60 * 1000;
const MAX_VERIFIER_TRANSCRIPT_CHARS = 80_000;
const MAX_RECOVERY_BRIEF_CHARS = 20_000;

const TERMINAL_STATUSES = new Set<GoalStatus>(["completed", "failed", "stopped"]);

function nowId() {
	return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

function clampNumber(value: number, min: number, max: number) {
	return Math.max(min, Math.min(max, value));
}

function oneLine(text: string, max = 80) {
	const normalized = text.replace(/\s+/g, " ").trim();
	return normalized.length <= max ? normalized : `${normalized.slice(0, max - 1)}…`;
}

function limitTail(text: string, maxChars: number) {
	if (text.length <= maxChars) return text;
	return `[Earlier content truncated: kept last ${maxChars.toLocaleString()} chars]\n\n${text.slice(-maxChars)}`;
}

function textFromContent(content: unknown): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	const parts: string[] = [];
	for (const item of content) {
		if (!item || typeof item !== "object") continue;
		const block = item as { type?: string; text?: string; thinking?: string; name?: string; arguments?: unknown };
		if (block.type === "text" && typeof block.text === "string") parts.push(block.text);
		else if (block.type === "thinking" && typeof block.thinking === "string") {
			// Keep thinking out of normal transcripts; it is usually hidden and can be very large.
			continue;
		} else if (block.type === "toolCall" && typeof block.name === "string") {
			parts.push(`[tool call: ${block.name} ${JSON.stringify(block.arguments ?? {})}]`);
		}
	}
	return parts.join("\n");
}

function getMessageTimestamp(message: unknown): number {
	if (!message || typeof message !== "object") return 0;
	const timestamp = (message as { timestamp?: unknown }).timestamp;
	return typeof timestamp === "number" ? timestamp : 0;
}

function isAssistantMessage(message: unknown): message is AssistantLike {
	return !!message && typeof message === "object" && (message as { role?: unknown }).role === "assistant";
}

function findLastAssistant(messages: unknown[] | readonly unknown[]): AssistantLike | undefined {
	for (let i = messages.length - 1; i >= 0; i--) {
		const message = messages[i];
		if (isAssistantMessage(message)) return message;
	}
	return undefined;
}

function extractGoalState(entry: SessionEntry): UGoalState | undefined {
	if (entry.type !== "custom" || entry.customType !== STATE_ENTRY) return undefined;
	const data = entry.data as Partial<UGoalState> | undefined;
	if (!data || data.version !== 1 || typeof data.goal !== "string" || typeof data.goalId !== "string") {
		return undefined;
	}
	return {
		version: 1,
		active: Boolean(data.active),
		goalId: data.goalId,
		goal: data.goal,
		status: data.status ?? "running",
		startedAt: typeof data.startedAt === "number" ? data.startedAt : Date.now(),
		updatedAt: typeof data.updatedAt === "number" ? data.updatedAt : Date.now(),
		continuationCount: typeof data.continuationCount === "number" ? data.continuationCount : 0,
		compactAttempts: typeof data.compactAttempts === "number" ? data.compactAttempts : 0,
		freshRunAttempts: typeof data.freshRunAttempts === "number" ? data.freshRunAttempts : 0,
		recoveryStage: data.recoveryStage ?? "none",
		freshContextActive: Boolean(data.freshContextActive),
		freshContextSince: typeof data.freshContextSince === "number" ? data.freshContextSince : undefined,
		freshCarryOver: typeof data.freshCarryOver === "string" ? data.freshCarryOver : undefined,
		lastFailure: typeof data.lastFailure === "string" ? data.lastFailure : undefined,
		lastVerifierFeedback: typeof data.lastVerifierFeedback === "string" ? data.lastVerifierFeedback : undefined,
		lastVerifierConfidence: typeof data.lastVerifierConfidence === "number" ? data.lastVerifierConfidence : undefined,
		lastVerifierAt: typeof data.lastVerifierAt === "number" ? data.lastVerifierAt : undefined,
	};
}

function serializeEntry(entry: SessionEntry): string | undefined {
	if (entry.type === "compaction") {
		return `[Compaction summary]\n${entry.summary}`;
	}
	if (entry.type === "branch_summary") {
		return `[Branch summary]\n${entry.summary}`;
	}
	if (entry.type === "custom_message") {
		return `[Custom message: ${entry.customType}]\n${textFromContent(entry.content)}`;
	}
	if (entry.type !== "message") return undefined;

	const message = entry.message as {
		role?: string;
		content?: unknown;
		toolName?: string;
		isError?: boolean;
		stopReason?: string;
		errorMessage?: string;
	};

	if (message.role === "user") return `[User]\n${textFromContent(message.content)}`;
	if (message.role === "assistant") {
		const suffix = message.stopReason ? ` stopReason=${message.stopReason}` : "";
		const error = message.errorMessage ? `\n[assistant error] ${message.errorMessage}` : "";
		return `[Assistant${suffix}]\n${textFromContent(message.content)}${error}`;
	}
	if (message.role === "toolResult") {
		const error = message.isError ? " error=true" : "";
		return `[Tool result: ${message.toolName ?? "unknown"}${error}]\n${textFromContent(message.content)}`;
	}
	return undefined;
}

function buildBranchTranscript(ctx: ExtensionContext, maxChars = MAX_VERIFIER_TRANSCRIPT_CHARS) {
	const branch = ctx.sessionManager.getBranch();
	const sections: string[] = [];
	for (const entry of branch) {
		const serialized = serializeEntry(entry);
		if (serialized?.trim()) sections.push(serialized.trim());
	}
	return limitTail(sections.join("\n\n---\n\n"), maxChars);
}

function buildRecoveryBrief(ctx: ExtensionContext, state: UGoalState) {
	const transcript = buildBranchTranscript(ctx, MAX_RECOVERY_BRIEF_CHARS);
	const parts = [
		"UGoal recovery brief for a fresh-context run.",
		"",
		"Original goal:",
		state.goal,
		"",
		state.lastVerifierFeedback ? `Last verifier feedback:\n${state.lastVerifierFeedback}\n` : "",
		state.lastFailure ? `Last failure:\n${state.lastFailure}\n` : "",
		"Recent transcript / summaries:",
		transcript,
	];
	return parts.filter(Boolean).join("\n");
}

function extractJsonObject(text: string): Record<string, unknown> | undefined {
	const fenced = text.match(/```(?:json)?\s*([\s\S]*?)\s*```/i);
	const candidates = [fenced?.[1], text];
	for (const candidate of candidates) {
		if (!candidate) continue;
		const trimmed = candidate.trim();
		try {
			const parsed = JSON.parse(trimmed);
			if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return parsed as Record<string, unknown>;
		} catch {
			// Try to extract the outermost object from non-strict prose.
		}
		const start = trimmed.indexOf("{");
		const end = trimmed.lastIndexOf("}");
		if (start !== -1 && end > start) {
			try {
				const parsed = JSON.parse(trimmed.slice(start, end + 1));
				if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return parsed as Record<string, unknown>;
			} catch {
				// Ignore this candidate.
			}
		}
	}
	return undefined;
}

function parseVerification(text: string): VerificationResult {
	const parsed = extractJsonObject(text);
	if (!parsed) {
		return {
			complete: false,
			confidence: 0,
			reason: "Verifier did not return parseable JSON.",
			remainingWork: "Run another continuation and produce clearer evidence of completion.",
			nextInstruction: "Continue the goal and explicitly close all remaining requirements.",
			raw: text,
		};
	}

	const confidenceRaw = parsed.confidence;
	const confidence =
		typeof confidenceRaw === "number"
			? clampNumber(confidenceRaw, 0, 1)
			: typeof confidenceRaw === "string"
				? clampNumber(Number.parseFloat(confidenceRaw), 0, 1)
				: 0;

	return {
		complete: parsed.complete === true,
		confidence: Number.isFinite(confidence) ? confidence : 0,
		reason: typeof parsed.reason === "string" ? parsed.reason : "No verifier reason provided.",
		remainingWork:
			typeof parsed.remaining_work === "string"
				? parsed.remaining_work
				: typeof parsed.remainingWork === "string"
					? parsed.remainingWork
					: "",
		nextInstruction:
			typeof parsed.next_instruction === "string"
				? parsed.next_instruction
				: typeof parsed.nextInstruction === "string"
					? parsed.nextInstruction
					: "Continue until the overall goal is complete.",
		raw: text,
	};
}

function getPiInvocation(args: string[]): { command: string; args: string[] } {
	const currentScript = process.argv[1];
	const isBunVirtualScript = currentScript?.startsWith("/$bunfs/root/");
	if (currentScript && !isBunVirtualScript && existsSync(currentScript)) {
		return { command: process.execPath, args: [currentScript, ...args] };
	}

	const execName = process.execPath.split(/[\\/]/).pop()?.toLowerCase() ?? "";
	const isGenericRuntime = /^(node|bun)(\.exe)?$/.test(execName);
	if (!isGenericRuntime) return { command: process.execPath, args };
	return { command: "pi", args };
}

function makeVerifierPrompt(state: UGoalState, transcript: string) {
	return [
		"You are a separate verifier agent for UGoal.",
		"Your only job is to decide whether the overall user goal is truly complete.",
		"Do NOT mark complete merely because the main agent made progress, finished a phase, wrote a plan, or claimed it is done.",
		"Mark complete only when the transcript contains concrete evidence that every material requirement of the original goal has been satisfied.",
		"If anything important is missing, untested, ambiguous, or only partially done, mark complete=false and give a specific next instruction.",
		"You may use read-only tools to inspect project state when the transcript alone is insufficient.",
		"Return exactly one JSON object and no prose.",
		"",
		"JSON schema:",
		'{"complete": boolean, "confidence": number, "reason": string, "remaining_work": string, "next_instruction": string}',
		"",
		"Original overall goal:",
		state.goal,
		"",
		state.lastVerifierFeedback ? `Previous verifier feedback:\n${state.lastVerifierFeedback}\n` : "",
		"Transcript and summaries from the main agent:",
		"<transcript>",
		transcript,
		"</transcript>",
	].filter(Boolean).join("\n");
}

function makeAutonomousSystemAppend(state: UGoalState) {
	return [
		"",
		"## UGoal autonomous goal mode",
		"UGoal is active. Treat the user's message as the overall Goal below, not as a one-turn request.",
		"Goal:",
		state.goal,
		"",
		"Operate without waiting for user supervision. Keep using available tools and continue until the whole Goal is complete.",
		"Do not stop after merely completing a phase, making a plan, or reporting partial progress.",
		"If you encounter an error, try to diagnose and work around it. If context becomes compacted, resume automatically from the preserved Goal.",
		"Only present a final answer when you genuinely believe the entire Goal is complete and can summarize the evidence.",
	].join("\n");
}

function makeContinuationPrompt(state: UGoalState, reason: string, feedback?: string) {
	return [
		"UGoal continuation request.",
		"Continue working autonomously on the same overall Goal. Do not ask the user for confirmation unless the Goal is impossible without missing external information.",
		"Do not stop at a stage boundary; stop only when the whole Goal is complete.",
		"",
		"Overall Goal:",
		state.goal,
		"",
		`Reason for continuation: ${reason}`,
		feedback ? `\nVerifier/recovery feedback:\n${feedback}` : "",
		"",
		"Next action: continue from the current state, close remaining gaps, verify your work with appropriate checks, and then provide a final completion report only if the overall Goal is fully satisfied.",
	].filter(Boolean).join("\n");
}

function makeFreshRunPrompt(state: UGoalState) {
	return [
		"UGoal is starting a fresh-context recovery run because the previous context or compaction recovery failed.",
		"The old conversational context has been intentionally cleared for the model; preserve and pursue the same overall Goal.",
		"",
		"Overall Goal:",
		state.goal,
		"",
		state.freshCarryOver ? `Carry-over brief from the previous run:\n${state.freshCarryOver}\n` : "",
		"Continue autonomously. Do not ask the user to restate the goal. Re-discover any needed project state with tools, complete the remaining work, run checks, and stop only when the overall Goal is fully done.",
	].filter(Boolean).join("\n");
}

export default function (pi: ExtensionAPI) {
	let state: UGoalState | undefined;
	let pendingDirectGoal: string | undefined;
	let lastInputWasExtension = false;
	let verificationInFlight = false;
	let proactiveCompactionInFlight = false;
	let recoveryCompactionInFlight = false;
	let suppressGoalPrompts = new Set<string>();
	let proactiveCompactCooldownUntil = 0;

	pi.registerFlag("ugoal", {
		description: "Enable UGoal autonomous goal loop",
		type: "boolean",
		default: true,
	});
	pi.registerFlag("ugoal-compact-percent", {
		description: "UGoal proactive compaction threshold as context-window percent",
		type: "string",
		default: String(DEFAULT_COMPACT_PERCENT),
	});
	pi.registerFlag("ugoal-max-continuations", {
		description: "Maximum verifier-driven continuations before UGoal gives up",
		type: "string",
		default: String(DEFAULT_MAX_CONTINUATIONS),
	});
	pi.registerFlag("ugoal-max-fresh-runs", {
		description: "Maximum fresh-context recovery runs per goal",
		type: "string",
		default: String(DEFAULT_MAX_FRESH_RUNS),
	});
	pi.registerFlag("ugoal-verifier-model", {
		description: "Optional verifier model as provider/model or model pattern (default: current model)",
		type: "string",
		default: "",
	});

	const enabled = () => {
		const value = pi.getFlag("ugoal");
		return value !== false && value !== "false";
	};

	const numberFlag = (name: string, fallback: number, min: number, max: number) => {
		const raw = pi.getFlag(name);
		const parsed = typeof raw === "number" ? raw : Number.parseFloat(String(raw ?? ""));
		return Number.isFinite(parsed) ? clampNumber(parsed, min, max) : fallback;
	};

	const compactPercent = () => numberFlag("ugoal-compact-percent", DEFAULT_COMPACT_PERCENT, 10, 95);
	const maxContinuations = () =>
		Math.floor(numberFlag("ugoal-max-continuations", DEFAULT_MAX_CONTINUATIONS, 1, 10_000));
	const maxFreshRuns = () => Math.floor(numberFlag("ugoal-max-fresh-runs", DEFAULT_MAX_FRESH_RUNS, 0, 20));
	const verifierModelFlag = () => String(pi.getFlag("ugoal-verifier-model") ?? "").trim();

	const persist = (why: string) => {
		if (!state) return;
		state.updatedAt = Date.now();
		pi.appendEntry(STATE_ENTRY, { ...state, persistReason: why });
	};

	const recordEvent = (kind: string, details: Record<string, unknown> = {}) => {
		pi.appendEntry(EVENT_ENTRY, {
			kind,
			goalId: state?.goalId,
			at: Date.now(),
			...details,
		});
	};

	const notify = (ctx: ExtensionContext, message: string, type: "info" | "warning" | "error" = "info") => {
		if (ctx.hasUI) ctx.ui.notify(`[UGoal] ${message}`, type);
	};

	const updateStatus = (ctx: ExtensionContext) => {
		if (!ctx.hasUI) return;
		if (!enabled()) {
			ctx.ui.setStatus(STATUS_KEY, undefined);
			return;
		}
		if (!state || !state.active || TERMINAL_STATUSES.has(state.status)) {
			ctx.ui.setStatus(STATUS_KEY, undefined);
			return;
		}
		const icon =
			state.status === "verifying" ? "🔎" : state.status === "recovering" ? "♻" : state.freshContextActive ? "↻" : "🎯";
		ctx.ui.setStatus(STATUS_KEY, `${icon} UGoal ${state.status}: ${oneLine(state.goal, 48)}`);
	};

	const startGoal = (goal: string, ctx: ExtensionContext) => {
		const trimmed = goal.trim();
		if (!trimmed) return;
		state = {
			version: 1,
			active: true,
			goalId: nowId(),
			goal: trimmed,
			status: "running",
			startedAt: Date.now(),
			updatedAt: Date.now(),
			continuationCount: 0,
			compactAttempts: 0,
			freshRunAttempts: 0,
			recoveryStage: "none",
			freshContextActive: false,
		};
		verificationInFlight = false;
		proactiveCompactionInFlight = false;
		recoveryCompactionInFlight = false;
		persist("start_goal");
		recordEvent("goal_started", { goal: trimmed });
		notify(ctx, `Goal started: ${oneLine(trimmed, 100)}`, "info");
		updateStatus(ctx);
	};

	const stopGoal = (ctx: ExtensionContext, status: GoalStatus, reason: string, type: "info" | "warning" | "error") => {
		if (!state) return;
		state.active = false;
		state.status = status;
		state.lastFailure = status === "failed" ? reason : state.lastFailure;
		persist(`stop_${status}`);
		recordEvent(`goal_${status}`, { reason });
		notify(ctx, reason, type);
		updateStatus(ctx);
	};

	const sendContinuation = (text: string, reason: string) => {
		if (!state || !state.active) return;
		suppressGoalPrompts.add(text);
		state.status = "running";
		persist(`send_continuation_${reason}`);
		recordEvent("continuation_queued", { reason });
		setTimeout(() => {
			pi.sendUserMessage(text, { deliverAs: "followUp" });
		}, 100);
	};

	const triggerFreshRun = (ctx: ExtensionContext, why: string) => {
		if (!state || !state.active) return;
		if (state.freshRunAttempts >= maxFreshRuns()) {
			state.recoveryStage = "failed";
			stopGoal(
				ctx,
				"failed",
				`Recovery failed: ${why}. Fresh-context retry limit reached; UGoal is giving up.`,
				"error",
			);
			return;
		}

		state.status = "recovering";
		state.recoveryStage = "fresh";
		state.freshRunAttempts += 1;
		state.freshContextActive = true;
		state.freshContextSince = Date.now();
		state.freshCarryOver = buildRecoveryBrief(ctx, state);
		state.lastFailure = why;
		persist("fresh_context_recovery");
		recordEvent("fresh_context_recovery_started", { why, attempt: state.freshRunAttempts });
		notify(ctx, `Compaction recovery failed; starting fresh-context run (${state.freshRunAttempts}/${maxFreshRuns()}).`, "warning");
		updateStatus(ctx);
		sendContinuation(makeFreshRunPrompt(state), "fresh_context_recovery");
	};

	const recoverFromError = (ctx: ExtensionContext, errorMessage: string) => {
		if (!state || !state.active) return;

		state.lastFailure = errorMessage;
		recordEvent("agent_error", { errorMessage, recoveryStage: state.recoveryStage });
		notify(ctx, `Agent error: ${oneLine(errorMessage, 140)}`, "error");

		if (state.freshContextActive || state.recoveryStage === "fresh") {
			state.recoveryStage = "failed";
			stopGoal(ctx, "failed", `Fresh-context run still failed: ${errorMessage}. UGoal is giving up.`, "error");
			return;
		}

		if (state.recoveryStage === "post_compact") {
			triggerFreshRun(ctx, `Agent still failed after compaction: ${errorMessage}`);
			return;
		}

		if (recoveryCompactionInFlight || state.recoveryStage === "compacting") {
			recordEvent("agent_error_while_compacting", { errorMessage });
			return;
		}

		state.status = "recovering";
		state.recoveryStage = "compacting";
		state.compactAttempts += 1;
		persist("error_compact_recovery_started");
		recoveryCompactionInFlight = true;
		updateStatus(ctx);
		notify(ctx, "Trying compaction recovery before continuing...", "warning");

		ctx.compact({
			customInstructions: [
				"UGoal error recovery compaction.",
				"Preserve the original Goal, all completed work, current blockers, exact errors, files changed/read, and concrete next steps.",
				`Original Goal: ${state.goal}`,
			].join("\n"),
			onComplete: () => {
				if (!state || !state.active) return;
				recoveryCompactionInFlight = false;
				state.recoveryStage = "post_compact";
				state.status = "running";
				persist("error_compact_recovery_completed");
				recordEvent("error_compact_recovery_completed", { attempt: state.compactAttempts });
				notify(ctx, "Compaction recovery completed; continuing the goal.", "info");
				updateStatus(ctx);
				sendContinuation(
					makeContinuationPrompt(
						state,
						"The previous run hit an error. Context has been compacted; continue from the summary and finish the overall Goal.",
						errorMessage,
					),
					"post_error_compaction",
				);
			},
			onError: (error) => {
				recoveryCompactionInFlight = false;
				const message = error instanceof Error ? error.message : String(error);
				recordEvent("error_compact_recovery_failed", { error: message });
				notify(ctx, `Compaction recovery failed: ${oneLine(message, 140)}`, "error");
				triggerFreshRun(ctx, `Compaction failed after agent error (${errorMessage}): ${message}`);
			},
		});
	};

	const maybeProactiveCompact = (ctx: ExtensionContext, why: string) => {
		if (!state || !state.active || state.freshContextActive || proactiveCompactionInFlight || recoveryCompactionInFlight) {
			return false;
		}
		if (Date.now() < proactiveCompactCooldownUntil) return false;
		const usage = ctx.getContextUsage();
		if (!usage || usage.tokens === null || usage.percent === null) return false;
		const threshold = compactPercent();
		if (usage.percent < threshold) return false;

		proactiveCompactionInFlight = true;
		proactiveCompactCooldownUntil = Date.now() + 60_000;
		state.status = "recovering";
		state.compactAttempts += 1;
		persist("proactive_compaction_started");
		recordEvent("proactive_compaction_started", {
			why,
			tokens: usage.tokens,
			contextWindow: usage.contextWindow,
			percent: usage.percent,
			threshold,
		});
		notify(ctx, `Context at ${usage.percent.toFixed(1)}%; compacting before continuing.`, "warning");
		updateStatus(ctx);

		ctx.compact({
			customInstructions: [
				"UGoal proactive compaction.",
				"Preserve the original Goal, completed work, current state, pending tasks, file changes, errors, and next steps so the agent can continue automatically.",
				`Original Goal: ${state.goal}`,
			].join("\n"),
			onComplete: () => {
				if (!state || !state.active) return;
				proactiveCompactionInFlight = false;
				state.status = "running";
				persist("proactive_compaction_completed");
				recordEvent("proactive_compaction_completed", { why });
				notify(ctx, "Proactive compaction completed; automatically continuing.", "info");
				updateStatus(ctx);
				sendContinuation(
					makeContinuationPrompt(
						state,
						"Context was proactively compacted to avoid running out of context. Resume from the compacted summary and keep working.",
					),
					"post_proactive_compaction",
				);
			},
			onError: (error) => {
				proactiveCompactionInFlight = false;
				const message = error instanceof Error ? error.message : String(error);
				recordEvent("proactive_compaction_failed", { why, error: message });
				notify(ctx, `Proactive compaction failed: ${oneLine(message, 140)}. Continuing anyway.`, "error");
				if (state?.active) {
					state.status = "running";
					state.lastFailure = `Proactive compaction failed: ${message}`;
					persist("proactive_compaction_failed_continue");
					sendContinuation(
						makeContinuationPrompt(
							state,
							"A proactive compaction attempt failed. Continue carefully, keep outputs concise, and reduce context pressure where possible.",
							message,
						),
						"proactive_compaction_failed",
					);
				}
			},
		});
		return true;
	};

	const runVerifier = async (ctx: ExtensionContext): Promise<VerificationResult> => {
		if (!state) throw new Error("No active UGoal state");
		const transcript = buildBranchTranscript(ctx);
		const prompt = makeVerifierPrompt(state, transcript);
		const tempDir = await mkdtemp(join(tmpdir(), "ugoal-verifier-"));
		const promptPath = join(tempDir, "prompt.md");
		try {
			await writeFile(promptPath, prompt, "utf8");
			const args = [
				"--mode",
				"json",
				"-p",
				"--no-session",
				"--no-extensions",
				"--tools",
				"read,grep,find,ls",
				"--no-skills",
				"--no-prompt-templates",
				"--no-context-files",
				"--no-themes",
			];
			const verifierModel = verifierModelFlag();
			if (verifierModel) {
				args.push("--model", verifierModel);
			} else if (ctx.model) {
				args.push("--model", `${ctx.model.provider}/${ctx.model.id}`);
			}
			const thinking = pi.getThinkingLevel();
			if (thinking) args.push("--thinking", thinking);
			args.push(`@${promptPath}`);

			const invocation = getPiInvocation(args);
			const result = await pi.exec(invocation.command, invocation.args, {
				cwd: ctx.cwd,
				timeout: VERIFY_TIMEOUT_MS,
			});

			let finalText = "";
			let finalError = "";
			for (const line of result.stdout.split(/\r?\n/)) {
				if (!line.trim()) continue;
				try {
					const event = JSON.parse(line) as {
						type?: string;
						message?: { role?: string; content?: unknown; stopReason?: string; errorMessage?: string };
					};
					if (event.type === "message_end" && event.message?.role === "assistant") {
						finalText = textFromContent(event.message.content);
						if (event.message.stopReason === "error" || event.message.stopReason === "aborted") {
							finalError = event.message.errorMessage || finalText || event.message.stopReason;
						}
					}
				} catch {
					// Ignore non-JSON lines.
				}
			}

			if (result.code !== 0 || finalError) {
				const message = finalError || result.stderr || `Verifier exited with code ${result.code}`;
				throw new Error(message.trim());
			}
			if (!finalText.trim()) {
				throw new Error(result.stderr.trim() || "Verifier produced no assistant output.");
			}
			return parseVerification(finalText);
		} finally {
			await rm(tempDir, { recursive: true, force: true });
		}
	};

	const verifyAndMaybeContinue = async (ctx: ExtensionContext) => {
		if (!state || !state.active || verificationInFlight) return;
		verificationInFlight = true;
		state.status = "verifying";
		persist("verification_started");
		recordEvent("verification_started");
		notify(ctx, "Starting independent verifier agent...", "info");
		updateStatus(ctx);

		try {
			const verification = await runVerifier(ctx);
			if (!state || !state.active) return;
			state.lastVerifierFeedback = [verification.reason, verification.remainingWork]
				.filter((part) => part.trim().length > 0)
				.join("\n");
			state.lastVerifierConfidence = verification.confidence;
			state.lastVerifierAt = Date.now();
			recordEvent("verification_completed", {
				complete: verification.complete,
				confidence: verification.confidence,
				reason: verification.reason,
				remainingWork: verification.remainingWork,
			});

			if (verification.complete) {
				state.status = "completed";
				state.active = false;
				persist("verification_complete_goal_done");
				notify(ctx, `Verifier confirmed completion (${Math.round(verification.confidence * 100)}%). UGoal stopping.`, "info");
				updateStatus(ctx);
				return;
			}

			if (state.continuationCount >= maxContinuations()) {
				stopGoal(
					ctx,
					"failed",
					`Verifier still says incomplete after ${state.continuationCount} continuations. UGoal is giving up.`,
					"error",
				);
				return;
			}

			state.continuationCount += 1;
			state.status = "running";
			state.recoveryStage = state.freshContextActive ? "fresh" : "none";
			persist("verification_incomplete_continue");
			notify(
				ctx,
				`Verifier says incomplete (${Math.round(verification.confidence * 100)}%): ${oneLine(verification.reason, 120)}`,
				"warning",
			);
			updateStatus(ctx);
			sendContinuation(
				makeContinuationPrompt(
					state,
					`Independent verifier found the overall Goal incomplete. Continuation ${state.continuationCount}/${maxContinuations()}.`,
					[verification.reason, verification.remainingWork, verification.nextInstruction]
						.filter((part) => part.trim().length > 0)
						.join("\n"),
				),
				"verifier_incomplete",
			);
		} catch (error) {
			const message = error instanceof Error ? error.message : String(error);
			recordEvent("verification_failed", { error: message });
			if (!state || !state.active) return;
			state.lastFailure = `Verifier failed: ${message}`;
			state.lastVerifierFeedback = `Verifier failed to produce a reliable completion judgment: ${message}`;
			persist("verification_failed_continue");
			notify(ctx, `Verifier failed; treating goal as incomplete: ${oneLine(message, 140)}`, "error");
			if (state.continuationCount >= maxContinuations()) {
				stopGoal(ctx, "failed", "Verifier failed and continuation limit is reached. UGoal is giving up.", "error");
				return;
			}
			state.continuationCount += 1;
			sendContinuation(
				makeContinuationPrompt(
					state,
					"The independent verifier failed, so UGoal is conservatively treating the overall Goal as incomplete.",
					message,
				),
				"verifier_failed",
			);
		} finally {
			verificationInFlight = false;
			if (state?.active) {
				state.status = "running";
				persist("verification_finished");
				updateStatus(ctx);
			}
		}
	};

	pi.on("session_start", (event, ctx) => {
		state = undefined;
		for (const entry of ctx.sessionManager.getBranch()) {
			const restored = extractGoalState(entry);
			if (restored) state = restored;
		}
		updateStatus(ctx);
		if (state?.active && !TERMINAL_STATUSES.has(state.status) && enabled()) {
			notify(ctx, `Restored active goal: ${oneLine(state.goal, 100)}`, "info");
			if ((event.reason === "startup" || event.reason === "reload") && ctx.isIdle()) {
				const prompt = makeContinuationPrompt(state, `UGoal session ${event.reason}; resume the active Goal automatically.`);
				sendContinuation(prompt, `session_${event.reason}_resume`);
			}
		}
	});

	pi.on("session_shutdown", (_event, ctx) => {
		if (ctx.hasUI) ctx.ui.setStatus(STATUS_KEY, undefined);
	});

	pi.on("input", (event) => {
		lastInputWasExtension = event.source === "extension";
		if (!enabled()) return { action: "continue" as const };
		if (event.source === "extension") return { action: "continue" as const };
		const text = event.text.trim();
		if (!text || text.startsWith("/")) return { action: "continue" as const };
		pendingDirectGoal = text;
		return { action: "continue" as const };
	});

	pi.on("before_agent_start", (event, ctx) => {
		if (!enabled()) return;
		const prompt = event.prompt.trim();
		const wasExtensionInput = lastInputWasExtension;
		const suppressed = suppressGoalPrompts.delete(event.prompt) || suppressGoalPrompts.delete(prompt);
		if (pendingDirectGoal && !wasExtensionInput && !suppressed) {
			startGoal(prompt || pendingDirectGoal, ctx);
		}
		pendingDirectGoal = undefined;

		// Fallback for modes where the input event may not have fired for an initial direct prompt.
		if (!state?.active && prompt && !prompt.startsWith("/") && !suppressed && !wasExtensionInput) {
			startGoal(prompt, ctx);
		}
		lastInputWasExtension = false;

		if (!state?.active || TERMINAL_STATUSES.has(state.status)) return;
		updateStatus(ctx);
		return { systemPrompt: `${event.systemPrompt}${makeAutonomousSystemAppend(state)}` };
	});

	pi.on("context", (event) => {
		if (!enabled() || !state?.active || !state.freshContextActive) return;
		const cutoff = state.freshContextSince ?? state.startedAt;
		const freshMessages = event.messages.filter((message) => getMessageTimestamp(message) >= cutoff);
		const prefix = {
			role: "user" as const,
			content: [
				{
					type: "text" as const,
					text: [
						"UGoal fresh-context boundary. Older conversation messages are intentionally hidden from this model call.",
						"Continue the same overall Goal autonomously.",
						"",
						"Overall Goal:",
						state.goal,
						state.freshCarryOver ? `\nCarry-over brief:\n${limitTail(state.freshCarryOver, 12_000)}` : "",
					].filter(Boolean).join("\n"),
				},
			],
			timestamp: cutoff,
		};
		return { messages: [prefix, ...freshMessages] };
	});

	pi.on("turn_end", (event, ctx) => {
		if (!enabled() || !state?.active) return;
		const message = event.message as AssistantLike;
		if (message.role !== "assistant") return;
		// Compact only between tool-use turns, where the agent is expected to continue anyway.
		if (message.stopReason === "toolUse") {
			maybeProactiveCompact(ctx, `turn_${event.turnIndex}`);
		}
	});

	pi.on("agent_end", async (event, ctx) => {
		if (!enabled() || !state?.active || TERMINAL_STATUSES.has(state.status)) return;
		updateStatus(ctx);

		if (verificationInFlight || proactiveCompactionInFlight || recoveryCompactionInFlight) return;
		if (ctx.hasPendingMessages()) return;

		const lastAssistant = findLastAssistant(event.messages);
		if (!lastAssistant) return;

		if (lastAssistant.stopReason === "aborted") {
			stopGoal(ctx, "stopped", "Agent was aborted. UGoal automation stopped for this goal.", "warning");
			return;
		}

		if (lastAssistant.stopReason === "error") {
			recoverFromError(ctx, lastAssistant.errorMessage || textFromContent(lastAssistant.content) || "Unknown agent error");
			return;
		}

		if (lastAssistant.stopReason === "length") {
			recordEvent("assistant_length_stop");
			sendContinuation(
				makeContinuationPrompt(
					state,
					"The assistant response hit the model length limit. Continue from exactly where it stopped and finish the overall Goal.",
				),
				"length_limit",
			);
			return;
		}

		// A normal stop means the main agent believes it is done. Verify with a fresh agent.
		await verifyAndMaybeContinue(ctx);
	});

	pi.on("session_compact", (_event, ctx) => {
		if (!enabled() || !state?.active || verificationInFlight || proactiveCompactionInFlight || recoveryCompactionInFlight) {
			return;
		}
		if (state.freshContextActive || TERMINAL_STATUSES.has(state.status)) return;
		recordEvent("external_compaction_detected");
		// If a user/manual/built-in compaction happened while a goal is active and nothing else is queued,
		// make sure the autonomous loop resumes after the compacted context is installed.
		setTimeout(() => {
			if (!state?.active) return;
			if (!ctx.isIdle() || ctx.hasPendingMessages()) return;
			sendContinuation(
				makeContinuationPrompt(
					state,
					"Context was compacted. Resume automatically from the compaction summary and keep working on the overall Goal.",
				),
				"external_compaction_resume",
			);
		}, 250);
	});

	pi.registerCommand("ugoal-status", {
		description: "Show UGoal autonomous goal status",
		handler: async (_args, ctx) => {
			if (!state) {
				notify(ctx, "No UGoal state in this session.", "info");
				return;
			}
			const lines = [
				`Status: ${state.status}${state.active ? " (active)" : ""}`,
				`Goal: ${state.goal}`,
				`Continuations: ${state.continuationCount}/${maxContinuations()}`,
				`Compactions: ${state.compactAttempts}`,
				`Fresh-context recoveries: ${state.freshRunAttempts}/${maxFreshRuns()}`,
				`Recovery stage: ${state.recoveryStage}`,
				state.lastVerifierFeedback ? `Last verifier feedback: ${state.lastVerifierFeedback}` : undefined,
				state.lastFailure ? `Last failure: ${state.lastFailure}` : undefined,
			].filter((line): line is string => Boolean(line));
			notify(ctx, lines.join("\n"), "info");
			updateStatus(ctx);
		},
	});

	pi.registerCommand("ugoal-stop", {
		description: "Stop UGoal automation for the current goal",
		handler: async (_args, ctx) => {
			if (!state?.active) {
				notify(ctx, "No active UGoal to stop.", "info");
				return;
			}
			stopGoal(ctx, "stopped", "UGoal automation stopped by user.", "warning");
		},
	});
}
