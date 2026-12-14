# Upstream drift log

One file per drift pass, newest first. Each pass diffs upstream
[`microsoft/agent-framework`](https://github.com/microsoft/agent-framework)
from the previous baseline to a new one and records what was ported, what
was already satisfied, and what does not apply here. Every item recorded as
landed was verified (full workspace build, `cargo test`, clippy
`--all-targets` and rustfmt, all green) before commit.

**Current upstream baseline: `b9385bb7` (2026-12-12).**

> The 2026-12-07 pass read `microsoft/agent-framework` itself (a blobless
> clone over the session's anonymous git proxy), closing the gap left by the
> 2026-11-23 and 2026-11-30 passes, which could only read a fork that had
> stopped syncing at `f8ade3e9`. Its window, `f8ade3e9..619153ce`, is
> therefore complete.
>
> Upstream rewrote its main into a single linear history after the
> 2026-10-19 pass, so `9d308951` (and every earlier baseline SHA) no longer
> resolves there. Baselines from `02005995` on are on the linear main, and
> the 2026-10-26 and 2026-11-02 passes both confirmed a plain
> `<baseline>..origin/main` range works again. See the window notes in those
> passes.

Deliberate exclusions live in [`SCOPE.md`](../../SCOPE.md); cite it rather
than re-arguing a boundary in a new pass. The July re-baseline's catalogue
of breaking changes is [`UPSTREAM_DRIFT.md`](../../UPSTREAM_DRIFT.md).

## Adding a pass

Create `YYYY-MM-DD-<upstream-sha>.md` (the date and short SHA of the new
baseline) with the pass's heading as its `#` title, add a row to the top of
the table below, and update the baseline line above. A follow-up against an
unchanged baseline takes the same SHA plus a short suffix.

## Passes

| File | Pass |
|---|---|
| [`2026-12-14-b9385bb7`](2026-12-14-b9385bb7.md) | Post-`619153ce` drift (one week, 42 commits): prompt-cache prefix for named agents, AG-UI client request and error fixes; the Foundry Hosting RC assessed and queued, with three confirmed hosting security gaps + Azure-ecosystem review (checked against `b9385bb7`, 2026-12-14) |
| [`2026-12-07-619153ce`](2026-12-07-619153ce.md) | Post-`f8ade3e9` drift against real upstream (three weeks, 145 commits): `hosting-mcp` ported, Foundry embeddings on `/openai/v1` + Cohere, A2A card checks and message-only hosting, workflow run claim + Azure-ecosystem review (checked against `619153ce`, 2026-12-07) |
| [`2026-11-30-f8ade3e9-round-2`](2026-11-30-f8ade3e9-round-2.md) | The queue: FIDES MCP labels, shell program resolution, bounded MCP reads, plus the fixes from an unmerged 2026-11-09 branch, and the PR #66 review round (same upstream baseline, `f8ade3e9`) |
| [`2026-11-23-f8ade3e9`](2026-11-23-f8ade3e9.md) | Post-`e2f52bc5` drift (2 days, 6 commits, no Python change) + a package-level cross-check of all 44 upstream packages, which found `hosting-mcp` unported since September + Azure-ecosystem review (checked against `f8ade3e9`, 2026-11-17) |
| [`2026-11-16-e2f52bc5`](2026-11-16-e2f52bc5.md) | Post-`ca65085e` drift (a fortnight, 198 commits) + Azure-ecosystem review (checked against `e2f52bc5`, 2026-11-15) |
| [`2026-11-02-ca65085e-round-5`](2026-11-02-ca65085e-round-5.md) | Parity push: harness, evaluation, Qdrant, Postgres, Valkey, cloud streaming (same upstream baseline, `ca65085e`) |
| [`2026-11-02-ca65085e-round-4`](2026-11-02-ca65085e-round-4.md) | Clearing the queue: Redis scope leak, AG-UI error echo, User-Agent, transport errors and more (same upstream baseline, `ca65085e`) |
| [`2026-11-02-ca65085e-round-3`](2026-11-02-ca65085e-round-3.md) | Anthropic server-tool replay + `pause_turn` continuation (same upstream baseline, `ca65085e`) |
| [`2026-11-02-ca65085e-round-2`](2026-11-02-ca65085e-round-2.md) | Queued fixes + the Azure Rust SDK review (same upstream baseline, `ca65085e`) |
| [`2026-11-02-ca65085e`](2026-11-02-ca65085e.md) | Post-`67ba500e` drift + Azure-ecosystem review (checked against `ca65085e`, 2026-11-01) |
| [`2026-10-26-67ba500e`](2026-10-26-67ba500e.md) | Post-`02005995` drift + Azure-ecosystem review (checked against `67ba500e`, 2026-10-24) |
| [`2026-10-21-02005995`](2026-10-21-02005995.md) | Post-`9d308951` drift + Go v0.2.0 skim (checked against `02005995`, 2026-10-21) |
| [`2026-10-19-9d308951`](2026-10-19-9d308951.md) | Post-`a75e803e` drift + Azure-ecosystem review (checked against `9d308951`, 2026-10-19) |
| [`2026-10-12-a75e803e`](2026-10-12-a75e803e.md) | Post-`301a43c` drift + Azure-ecosystem review (checked against `a75e803e`, 2026-10-12) |
| [`2026-10-05-301a43c`](2026-10-05-301a43c.md) | Post-`dc8e226` drift + Azure-ecosystem review (checked against `301a43c`, 2026-10-05) |
| [`2026-09-30-dc8e226-hosting-tool-calls`](2026-09-30-dc8e226-hosting-tool-calls.md) | Tool-call serialization on both hosting surfaces (same upstream baseline, `dc8e226`) |
| [`2026-09-30-dc8e226-pr28-review`](2026-09-30-dc8e226-pr28-review.md) | Review round on PR #28 (same upstream baseline, `dc8e226`) |
| [`2026-09-30-dc8e226-foundry-memory`](2026-09-30-dc8e226-foundry-memory.md) | Verification pass + the Foundry memory provider (same upstream baseline, `dc8e226`) |
| [`2026-09-28-dc8e226`](2026-09-28-dc8e226.md) | Post-`6606bef` drift + Azure-ecosystem review (checked against `dc8e226`, 2026-09-28) |
| [`2026-09-21-6606bef`](2026-09-21-6606bef.md) | Post-`061dc28` drift + Azure-ecosystem review (checked against `6606bef`, 2026-09-21) |
| [`2026-09-14-061dc28`](2026-09-14-061dc28.md) | Post-`010a43a` drift + Azure-ecosystem review (checked against `061dc28`, 2026-09-14) |
| [`2026-09-07-010a43a`](2026-09-07-010a43a.md) | Post-`b5d9f4b` drift + Azure-ecosystem review (checked against `010a43a`, 2026-09-07) |
| [`2026-08-31-b5d9f4b`](2026-08-31-b5d9f4b.md) | Post-`d8d07eb` drift (checked against `b5d9f4b`, 2026-08-31) |
| [`2026-08-29-d8d07eb`](2026-08-29-d8d07eb.md) | Post-`e6d8d99` drift (checked against `d8d07eb`, 2026-08-29) |
| [`2026-08-26-e6d8d99`](2026-08-26-e6d8d99.md) | Post-`a63d462` drift (checked against `e6d8d99`, 2026-08-26) |
| [`2026-08-24-a63d462`](2026-08-24-a63d462.md) | Post-`e1326eb` drift (checked against `a63d462`, 2026-08-24) |
| [`2026-08-20-e1326eb`](2026-08-20-e1326eb.md) | Post-`5c06755` drift (checked against `e1326eb`, 2026-08-20) |
| [`2026-08-16-5c06755`](2026-08-16-5c06755.md) | Post-`2eb8fbb` drift (checked against `5c06755`, 2026-08-16) |
| [`2026-08-11-2eb8fbb`](2026-08-11-2eb8fbb.md) | Post-`266206e` drift (checked against `2eb8fbb`, 2026-08-11) |
| [`2026-08-07-266206e`](2026-08-07-266206e.md) | Post-`4b1afd90` drift (checked against `266206e`, 2026-08-07) |
| [`2026-08-07-4b1afd90`](2026-08-07-4b1afd90.md) | Post-`beb65b21` drift (checked against `4b1afd90`, 2026-08-07) |
| [`2026-07-13-beb65b21`](2026-07-13-beb65b21.md) | Post-`68136ee` drift (checked against `beb65b21`, 2026-07-13) |
| [`2026-07-68136ee-rebaseline`](2026-07-68136ee-rebaseline.md) | The `68136ee` re-baseline: what landed and what remained (2026-07) |
