"""Instrumented Inductor backend; never falls back to eager on compile failure."""
import time
import torch


class CompileTracker:
    def __init__(self,inductor_options=None):
        self.inductor_options=inductor_options or {}
        self.graphs = []
        self.compile_wall_ms = 0.0

    def backend(self, gm, example_inputs):
        from torch._dynamo.backends.registry import lookup_backend
        targets = [str(n.target) for n in gm.graph.nodes if n.op == 'call_function']
        self.graphs.append(dict(nodes=len(list(gm.graph.nodes)), custom_ops=sum('flashdecoding.decode' in t for t in targets), targets=targets))
        start=time.perf_counter()
        # Request the eager FP16 rounding points. This reduces precision-cast
        # elision but is not a bitwise-equivalence guarantee: isolated fused
        # RoPE still differs on our T4/PyTorch 2.5.1 stack. Speed experiments
        # disable numeric gates and report PPL/MMLU separately.
        import torch._inductor.config as config
        with config.patch(emulate_precision_casts=True,**self.inductor_options):
            result=lookup_backend('inductor')(gm,example_inputs)
        self.compile_wall_ms+=(time.perf_counter()-start)*1000
        return result

    def wrap(self, fn):
        # No implicit CUDA graphs, no eager fallback, and no partial graphs.
        return torch.compile(fn,backend=self.backend,fullgraph=True,dynamic=True)

    def report(self):
        from torch._dynamo.utils import counters
        return dict(emulate_precision_casts=True,inductor_options=self.inductor_options,compile_graph_count=len(self.graphs),compile_backend_ms=self.compile_wall_ms,
                    compile_graph_breaks=sum(counters['graph_break'].values()),
                    compile_custom_op_nodes=sum(g['custom_ops'] for g in self.graphs),
                    graphs=self.graphs)
