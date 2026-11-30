# Copyright (c) OpenMMLab. All rights reserved.
import torch
from mmengine.hooks import IterTimerHook, LoggerHook
from transformers import Qwen2ForCausalLM

from xtuner.model import LLaVAModel

#######################################################################
#                          PART 1  Settings                           #
#######################################################################
llm_name_or_path = 'Qwen/Qwen2.5-7B-Instruct'

#######################################################################
#                          PART 2  Model                              #
#######################################################################
model = dict(
    type=LLaVAModel,
    freeze_llm=False,
    pretrained_pth=None,
    train_stage='2',
    llm=dict(
        type=Qwen2ForCausalLM.from_pretrained,
        pretrained_model_name_or_path=None,
        config_name_or_path=llm_name_or_path,
        state_dict={},
        torch_dtype=torch.float16)
    )

#######################################################################
#                           PART 3  Runtime                           #
#######################################################################
# configure default hooks
default_hooks = dict(
    # record the time of every iteration.
    timer=dict(type=IterTimerHook),
    # print log every 10 iterations.
    logger=dict(type=LoggerHook, log_metric_by_epoch=False, interval=10),
)

# configure environment
env_cfg = dict(
    # whether to enable cudnn benchmark
    cudnn_benchmark=False,
    # set multi process parameters
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    # set distributed parameters
    dist_cfg=dict(backend='nccl'),
)

# set visualizer
visualizer = None

# set log level
log_level = 'INFO'

# Defaults to use random seed and disable `deterministic`
randomness = dict(seed=None, deterministic=False)

# set log processor
log_processor = dict(by_epoch=False)
