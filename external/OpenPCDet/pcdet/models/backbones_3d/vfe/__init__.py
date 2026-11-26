from pcdet.models.lazy_registry import LazyRegistry

__all__ = LazyRegistry(__package__, {'VFETemplate': ('.vfe_template', 'VFETemplate'), 'MeanVFE': ('.mean_vfe', 'MeanVFE'), 'PillarVFE': ('.pillar_vfe', 'PillarVFE'), 'ImageVFE': ('.image_vfe', 'ImageVFE'), 'DynMeanVFE': ('.dynamic_mean_vfe', 'DynamicMeanVFE'), 'DynPillarVFE': ('.dynamic_pillar_vfe', 'DynamicPillarVFE'), 'DynamicPillarVFESimple2D': ('.dynamic_pillar_vfe', 'DynamicPillarVFESimple2D'), 'DynamicVoxelVFE': ('.dynamic_voxel_vfe', 'DynamicVoxelVFE')})
