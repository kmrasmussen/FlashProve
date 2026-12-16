# kv-prove Local Web UI (Milestone 2.5)

Interactive zero-dependency web dashboard backed directly by the compiled Lean 4 `kv-prove-cli` binary.

## Launch

From `kv-prove/`:

```bash
lake build && python3 ui/server.py --port 8765
```

Then open <http://127.0.0.1:8765> in your browser.

## Features

- **Multi-turn chat** over a readable 16-token synthetic vocabulary (`<tool_call>`, `</tool_call>`, `transfer`, `100`, `900`, `cat`, `dog`, etc.)
- **Dense GQA (`experts=0`) vs. MoE (`experts=2`)** toggle and configurable greedy generation length
- **Side-by-side verification** of incremental `runChunk` / `turnMatchesExact` / `sessionMatchesExact` against full-prefix `IntegerTransformer.model` / `fullSessionMatchesExact`
- **Live append-only KV-cache inspector** showing actual clamped 12-bit integer keys and values per layer
- **Attack simulator** (*Forge 1 Output Token* and *Corrupt Past KV Entry*) with immediate red mismatch detection
- **Cumulative work saved chart** comparing Incremental $O(N)$ vs. Naive repeated FlashProve $O(N^2)$ token-layers
