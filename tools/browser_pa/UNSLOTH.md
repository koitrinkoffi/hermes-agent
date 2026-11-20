# Provenance

`page_agent.js` is Unsloth Studio's in-page browser agent, taken on 2026-11-20 from
https://github.com/unslothai/unsloth at main (last change to the file: `0081d9eb41ef`,
2026-11-13, "Studio: tighten browser use gates and fix floating browser window state (#17594)"):

    studio/frontend/src/features/browser/agent/page-agent.ts

TypeScript types are stripped; the logic is unchanged. The upstream file is AGPL-3.0, and so is
this copy.

The rest of `tools/browser_pa` is written for Hermes. It follows Unsloth's design without copying
code: one tool per action, refs from the page snapshot, and the wait after each action modelled
on `page-wait.ts` (open requests and DOM quiet).

To update: diff the upstream `page-agent.ts` against the last commit noted above, port the
change, and record the new commit here.
