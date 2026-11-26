from pcdet.models.lazy_registry import LazyRegistry

__all__ = LazyRegistry(__package__, {'Detector3DTemplate': ('.detector3d_template', 'Detector3DTemplate'), 'SECONDNet': ('.second_net', 'SECONDNet'), 'PartA2Net': ('.PartA2_net', 'PartA2Net'), 'PVRCNN': ('.pv_rcnn', 'PVRCNN'), 'PointPillar': ('.pointpillar', 'PointPillar'), 'PointRCNN': ('.point_rcnn', 'PointRCNN'), 'SECONDNetIoU': ('.second_net_iou', 'SECONDNetIoU'), 'CaDDN': ('.caddn', 'CaDDN'), 'VoxelRCNN': ('.voxel_rcnn', 'VoxelRCNN'), 'CenterPoint': ('.centerpoint', 'CenterPoint'), 'PillarNet': ('.pillarnet', 'PillarNet'), 'PVRCNNPlusPlus': ('.pv_rcnn_plusplus', 'PVRCNNPlusPlus'), 'MPPNet': ('.mppnet', 'MPPNet'), 'MPPNetE2E': ('.mppnet_e2e', 'MPPNetE2E'), 'VoxelNeXt': ('.voxelnext', 'VoxelNeXt'), 'TransFusion': ('.transfusion', 'TransFusion'), 'BevFusion': ('.bevfusion', 'BevFusion')})


def build_detector(model_cfg, num_class, dataset):
    model = __all__[model_cfg.NAME](
        model_cfg=model_cfg, num_class=num_class, dataset=dataset
    )

    return model
