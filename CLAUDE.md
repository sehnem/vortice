# vortice

Read [AGENTS.md](AGENTS.md) first: the rules, the quality gate and the numerics policy
live there. The plan of record is `plans/00-master-plan.md` (local only: `plans/` is not versioned).

Quick commands (from the repository root):

```bash
make check                              # the full quality gate
make -C debug test                      # oracle tooling tests (uses the reference's venv)
make -C debug capture S=cs120_day J=8   # reference store
make -C debug compare S=cs120_day       # reference vs vortice, stage by stage
```

The reference implementation (the unreleased prototype) lives in `../vortice-prototype`; its
interpreter (`../vortice-prototype/.venv/bin/python`) runs the oracle. Never edit it to make a
comparison pass. Everything about it is in `plans/appendix-prototype.md`; plans, docs
and code describe vortice only.
