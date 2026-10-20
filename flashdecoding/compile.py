"""Instrumented Inductor backend; never falls back to eager on compile failure."""
import time
import torch


class CompileTracker:
    def __init__(self):
        self.graphs = []
        self.compile_wall_ms = 0.0

    def backend(self, gm, example_inputs):
        from torch._dynamo.backends.registry import lookup_backend
        targets = [str(n.target) for n in gm.graph.nodes if n.op == 'call_function']
        self.graphs.append(dict(nodes=len(list(gm.graph.nodes)), custom_ops=sum('flashdecoding.decode' in t for t in targets), targets=targets))
        start=time.perf_counter()
        # Preserve the FP16 rounding points of eager Qwen operations rather
        # than letting fusion silently elide intermediate precision casts.
        import torch._inductor.config as config
        with config.patch(emulate_precision_casts=True):
            result=lookup_backend('inductor')(gm,example_inputs)
        self.compile_wall_ms+=(time.perf_counter()-start)*1000
        return result

    def wrap(self, fn):
        # No implicit CUDA graphs, no eager fallback, and no partial graphs.
        return torch.compile(fn,backend=self.backend,fullgraph=True,dynamic=True)

    def report(self):
        from torch._dynamo.utils import counters
        return dict(emulate_precision_casts=True,compile_graph_count=len(self.graphs),compile_backend_ms=self.compile_wall_ms,
                    compile_graph_breaks=sum(counters['graph_break'].values()),
                    compile_custom_op_nodes=sum(g['custom_ops'] for g in self.graphs),
                    graphs=self.graphs)
