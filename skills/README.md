# CJC-Lang Claude Code skills (sources)

Versioned sources for project skills, so they can be reviewed in a PR like code.

| Skill | Purpose | Built in |
| --- | --- | --- |
| `cjc-audit/` | soundness, determinism and accuracy audits of CJC-Lang code; hands maths to Scholium | DAPP Phase 0 step 7 |
| `cjc-change-journal/` | `docs/journal/NNNN-*.md` entries with verification, measurements, teacher and interview version | DAPP Phase 0 step 7 |

Both were written following the `skill-creator` skill's guidance (trigger-rich description,
lean SKILL.md, detail in `references/`, test prompts in `evals/evals.json`). Its eval loop and
description optimiser were **not run**: they drive the `claude` CLI, which is not installed on
this machine.

**Not installed yet.** Claude Code loads user skills from `~/.claude/skills/` (where the other
`cjc-*` skills live). Installing changes every session, so it is Adam's call:

```powershell
Copy-Item -Recurse skills\cjc-audit, skills\cjc-change-journal $HOME\.claude\skills\
```
