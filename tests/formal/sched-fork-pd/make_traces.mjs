#!/usr/bin/env node
// Writes traces.itf.jsonl.gz: random runs and witness runs of each configuration of schedForkPd.qnt, one ITF document
// on each line. The Rust test fork_pd_model (sched/batch_pd_tests/fork_pd_model.rs) replays them. The same seed gives the same file.
// usage: FV_MJS=<path of fv.mjs of the formal-verification skill> node make_traces.mjs
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const fv = process.env.FV_MJS;
if (!fv) throw new Error("Set FV_MJS to the path of fv.mjs of the formal-verification skill.");

// The name is the CONFIG value. The test builds the same configuration from "#meta".check. Some plans take away the
// client that leaves and the thought that closes early, so that more runs reach the answer phase.
const answers = { MAX_CLEARS: 0, MAX_CANCELS: 0 };
// The replay calls the real ActiveRequests::cancel, so its three steps are one step in these runs.
const api = { MAX_API: 1, API_STEPS: false };
const plans = [
	{ name: "pool", n: 14, witnesses: ["noFork", "noFreshPause", "noBusyResume"] },
	{ name: "pool", n: 14, witnesses: ["noAppend", "noLift"], budgets: answers },
	{ name: "pool", n: 6, witnesses: ["noLateFork", "noPauseWithEnd"], budgets: { ...answers, MAX_BUSY: 0, MAX_PEND: 0 } },
	{ name: "pool", n: 6, witnesses: ["noFullAnswer"], budgets: { ...answers, MAX_FULL: 2, MAX_PEND: 0, MAX_PAUSES: 0, MAX_BUSY: 0 } },
	{ name: "choices", n: 12, witnesses: ["noFullSibling"], budgets: { MAX_CANCELS: 0, MAX_FULL: 2 } },
	{ name: "append", n: 20, witnesses: ["noSecondAppend", "noOverLimitAnswer"], budgets: { ...answers, MAX_FULL: 1 } },
	{ name: "kept", n: 20, steps: 100, witnesses: ["noKept"], budgets: { ...answers, MAX_PAUSES: 0, MAX_PEND: 2 } },
	{ name: "kept", n: 6, steps: 100, witnesses: ["noKeptWait"], budgets: { ...answers, MAX_PAUSES: 0, MAX_PEND: 3 } },
	{ name: "classes", n: 20, witnesses: ["noKept"], budgets: { ...answers, MAX_STOPS: 1 } },
	{ name: "pd", n: 20, witnesses: ["noClaim", "noStagedTicket"] },
	{ name: "pdslot", n: 10, witnesses: ["noClaim"] },
	{ name: "prefix", n: 14, witnesses: ["noPrefixWait", "noPausedBlock"], budgets: { MAX_STOPS: 1 } },
	{ name: "three", n: 16, witnesses: ["noTwoPaused", "noPauseWithEnd"], budgets: { MAX_CANCELS: 0, MAX_PAUSES: 2, MAX_STOPS: 1 } },
	{ name: "resume", n: 20, witnesses: ["noLateWait"], budgets: { MAX_CANCELS: 0, MAX_PEND: 2, MAX_FULL: 1 } },
	{ name: "resume", n: 6, witnesses: ["noFullResume"], budgets: { MAX_CANCELS: 0, MAX_PEND: 0, MAX_FULL: 2 } },
	{ name: "resume", n: 10, witnesses: ["noOldId", "noSecondId"], budgets: { MAX_CANCELS: 0, MAX_RESERVES: 2, MAX_PAUSES: 2 } },
	{ name: "resume", n: 8, witnesses: ["noSlowPaused"], budgets: { MAX_CANCELS: 0, MAX_PEND: 0, MAX_SLOW: 1, MAX_PARTS: 2 } },
	{ name: "pool", n: 12, witnesses: ["noGroupCancel", "noQueuedCancel", "noLateTrack"], budgets: { ...api, ...answers } },
	{ name: "append", n: 12, witnesses: ["noSettled"], budgets: { ...api, ...answers, MAX_RESERVES: 1 } },
	{ name: "pd", n: 8, witnesses: ["noQueuedCancel"], budgets: { ...api, MAX_CANCELS: 0 } },
	{ name: "pool", n: 10, witnesses: ["noPartLeader"], budgets: { ...answers, MAX_PARTS: 2, MAX_SLOW: 1 } },
	{ name: "pool", n: 4, witnesses: ["noLostSettle"], budgets: { ...api, ...answers, MAX_BUSY: 0, MAX_PEND: 0, MAX_PAUSES: 0, MAX_READS: 0, MAX_TICKS: 0 } },
	{ name: "implicit", n: 16, witnesses: ["noImplicitHold", "noSlowMark", "noFastAgain"], budgets: { MAX_CANCELS: 0, MAX_PEND: 3 } },
	{ name: "implicit", n: 12, witnesses: ["noPausedCompile", "noBareResume"], budgets: { MAX_CANCELS: 0, MAX_PEND: 3, MAX_BUSY: 0, MAX_FULL: 1, MAX_PAUSES: 2 } },
	{ name: "implicitpair", n: 10, witnesses: ["noPausedOrder"], budgets: { MAX_CANCELS: 0, MAX_PEND: 2, MAX_BUSY: 0, MAX_PAUSES: 2 } },
	{ name: "softanswer", n: 14, witnesses: ["noBareAppend", "noBareSibling"], budgets: { ...answers, MAX_PEND: 2, MAX_FULL: 1 } },
	{ name: "implicit", n: 16, witnesses: ["noDeadResume"], budgets: { MAX_CANCELS: 0, MAX_DEAD: 2 } },
	{ name: "implicitpair", n: 10, witnesses: ["noDeadPair"], budgets: { MAX_CANCELS: 0, MAX_PEND: 0, MAX_BUSY: 0, MAX_DEAD: 2 } },
	{ name: "softanswer", n: 14, witnesses: ["noDeadLeader", "noDeadSibling", "noDeadAnswer"], budgets: { ...answers, MAX_PEND: 0, MAX_BUSY: 0, MAX_DEAD: 3 } },
	{ name: "resume", n: 8, witnesses: ["noDeadTurn"], budgets: { MAX_CANCELS: 0, MAX_DEAD: 2 } },
].map((plan) => ({ ...plan, budgets: { MAX_TICKS: 3, ...plan.budgets } }));
const spec = readFileSync(join(here, "schedForkPd.qnt"), "utf8");
const { quint, syncCommit, covers } = JSON.parse(readFileSync(join(here, "fv.json"), "utf8"));

/** Replace the value of one bound of the spec. */
function bound(key, value) {
	const [from] = spec.match(new RegExp(`pure val ${key} = \\S+`)) ?? [];
	if (!from) throw new Error(`no bound ${key} in the spec`);
	return { from, to: `pure val ${key} = ${JSON.stringify(value)}` };
}

function traces({ name, n, steps = 60, witnesses, budgets = {} }) {
	const dir = mkdtempSync(join(tmpdir(), "fork-pd-traces-"));
	writeFileSync(join(dir, "schedForkPd.qnt"), spec);
	const replace = Object.entries({ CONFIG: name, ...budgets }).filter(([key, value]) => bound(key, value).from !== bound(key, value).to);
	const record = {
		spec: "schedForkPd.qnt", quint, invariants: ["noLostJob"], syncCommit, covers,
		checks: [{ name, why: "traces", expect: "pass", ...(replace.length > 0 && { replace: replace.map(([key, value]) => bound(key, value)) }) }],
		traces: { check: name, witnesses, n, steps, seed: "0x5eed", out: "part.itf.jsonl.gz" },
	};
	writeFileSync(join(dir, "fv.json"), JSON.stringify(record));
	return new Promise((done, stop) => {
		const run = spawn(process.execPath, [fv, "traces", dir], { stdio: "inherit" });
		run.on("close", (status) => {
			const part = status === 0 && readFileSync(join(dir, "part.itf.jsonl.gz"));
			rmSync(dir, { recursive: true, force: true });
			if (part) done(part);
			else stop(new Error(`the traces of ${name} failed`));
		});
	});
}

// Three plans at a time. A gzip file can have more than one member.
const parts = [];
const next = plans.entries();
await Promise.all([1, 2, 3].map(async () => {
	for (const [i, plan] of next) parts[i] = await traces(plan);
}));
writeFileSync(join(here, "traces.itf.jsonl.gz"), Buffer.concat(parts));
