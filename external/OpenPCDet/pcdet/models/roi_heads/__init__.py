from pcdet.models.lazy_registry import LazyRegistry

__all__ = LazyRegistry(__package__, {'RoIHeadTemplate': ('.roi_head_template', 'RoIHeadTemplate'), 'PartA2FCHead': ('.partA2_head', 'PartA2FCHead'), 'PVRCNNHead': ('.pvrcnn_head', 'PVRCNNHead'), 'SECONDHead': ('.second_head', 'SECONDHead'), 'PointRCNNHead': ('.pointrcnn_head', 'PointRCNNHead'), 'VoxelRCNNHead': ('.voxelrcnn_head', 'VoxelRCNNHead'), 'MPPNetHead': ('.mppnet_head', 'MPPNetHead'), 'MPPNetHeadE2E': ('.mppnet_memory_bank_e2e', 'MPPNetHeadE2E')})
