#!/usr/bin/env python3
"""Trace the original KITTI matcher for the three-class evaluation tools."""
import ast
from pathlib import Path
import numpy as np
import analyze_vehicle_results as analysis

ROOT = Path(__file__).resolve().parents[1]


def traced_matcher():
    """Add observational hooks to the original TP/FP/FN increments only."""
    path = ROOT / 'external/OpenPCDet/pcdet/datasets/kitti/kitti_object_eval_python/eval.py'
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'compute_statistics_jit')
    node.decorator_list = []
    class Trace(ast.NodeTransformer):
        def visit_AugAssign(self, n):
            if isinstance(n.target, ast.Name) and n.target.id in {'tp', 'fp', 'fn'} and isinstance(n.op, ast.Add):
                kind = n.target.id
                pair = {'tp': "('TP', i, det_idx)", 'fn': "('FN', i, -1)", 'fp': "('FP', -1, i)"}[kind]
                return [n, ast.parse(f'trace.append({pair})').body[0]]
            return n
    node = Trace().visit(node)
    ast.fix_missing_locations(node)
    ctx = {'np': np, 'trace': []}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ctx)
    return ctx
