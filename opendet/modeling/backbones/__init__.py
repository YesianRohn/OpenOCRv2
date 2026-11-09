__all__ = ['build_backbone']


def build_backbone(config):
    # det backbone
    from .hgnetv2 import HGNetV2
    from .repvit import RepSVTR_det

    support_dict = ['RepSVTR_det', 'HGNetV2']

    module_name = config.pop('name')
    assert module_name in support_dict, Exception(
        'det backbone only support {}'.format(support_dict))
    module_class = eval(module_name)(**config)
    return module_class
