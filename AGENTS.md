# AGENTS

## Reference log

[`engine/linux/ORDER_OF_EVENTS.md`](engine/linux/ORDER_OF_EVENTS.md) is the full record of the 5600M
Vulkan work: every event in the order it happened, the data behind it, the innovations ledger, the
rejected ideas, the instrument hooks and the open items. Read it before re-deriving anything about
that card, and before trusting a single number measured on it: the record states its own rules
(AC power, lid open, nothing else running, cooled to 65 C, one pinned process) and the traps
(RADV defaults to GTT placement, `GGML_VK_VISIBLE_DEVICES` picks the device, the iGPU benches at
0.5 tok/s). The human report is [`engine/linux/ORDER_OF_EVENTS.html`](engine/linux/ORDER_OF_EVENTS.html);
both files are generated, by `engine/linux/order_of_events.py` and
`engine/linux/order_of_events_md.py`.

## Agent skills

### Issue tracker

Issues live as local markdown files under `.scratch/<feature>/`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `CONTEXT.md` at root plus `docs/adr/`. See `docs/agents/domain.md`.
