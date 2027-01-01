# Agent interfaces

Phase 5 ships a local stdio MCP example, `meshyni_mcp.example.json`, and a
project-scoped Python SDK. Phase 3.8A adds `--enable-workflow` (see
`meshyni_mcp_workflow.example.json`) to expose read-only `capabilities`,
`workflow_plan`, and `workflow_inspect` plus permission-gated
`workflow_execute` (add `--allow-write`, `--allow-render`, and optionally
`--allow-cuda` for CUDA stages) while preserving the exact Phase 5 default
read-only tool surface when `--enable-workflow` is omitted. See [Python
quickstart](../python/README.md) and [Workflow schema](../docs/WORKFLOW_SCHEMA.md).
Configure the example with a trusted native binary and a dedicated project
root; permission flags are opt-in. It is deliberately not installed in global
agent settings. The shared versioned native third-party plugin ABI remains
planned, not implemented by the stdio adapter (internal C++ 3.8B–E hooks use
`meshyni::workflow::CapabilityRegistry`).

Phase 3.8F: with --enable-workflow the optional workflow_operation tool invokes one registered native capability using explicit typed data and run receipts. shot_sequence requires --allow-write and --allow-render; it renders at most 96 new frames per call and can resume a native managed shot with resume=true only after receipt verification. CUDA profiles additionally require --allow-cuda. Existing default P5 read-only tool names are unchanged. Discover native capability IDs and limits with capabilities(operation).
