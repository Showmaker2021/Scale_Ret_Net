import os, random, math, time
import pytz
import argparse
import pprint as pp
from datetime import datetime

from Trainer import Trainer
from utils import *


def args2dict(args):
    env_params = {"problem_size": args.problem_size, "pomo_size": args.pomo_size}
    model_params = {"problem_size": args.problem_size, "pomo_size": args.pomo_size, "embedding_dim": args.embedding_dim, "sqrt_embedding_dim": args.sqrt_embedding_dim,
                    "encoder_layer_num": args.encoder_layer_num, "decoder_layer_num": args.decoder_layer_num,
                    "qkv_dim": args.qkv_dim, "head_num": args.head_num, "logit_clipping": args.logit_clipping,
                    "ff_hidden_dim": args.ff_hidden_dim, "num_experts": args.num_experts, "eval_type": args.eval_type,
                    "norm": args.norm, "norm_loc": args.norm_loc, "expert_loc": args.expert_loc, "problem": args.problem,
                    "topk": args.topk, "routing_level": args.routing_level, "routing_method": args.routing_method,
                    "use_retention_decoder": args.use_retention_decoder,
                    "retention_layer_num": args.retention_layer_num,
                    "retention_decay": args.retention_decay,
                    "use_retention_encoder": args.use_retention_encoder,
                    "refinement_layer_num": args.refinement_layer_num,
                    "use_dtm": args.use_dtm,
                    "use_spatial_decay": args.use_spatial_decay,
                    "encoder_type": args.encoder_type}
    optimizer_params = {"optimizer": {"lr": args.lr, "weight_decay": args.weight_decay},
                        "scheduler": {"milestones": args.milestones, "gamma": args.gamma}}
    trainer_params = {"epochs": args.epochs, "train_episodes": args.train_episodes,
                      "train_batch_size": args.train_batch_size, "validation_interval": args.validation_interval,
                      "model_save_interval": args.model_save_interval, "checkpoint": args.checkpoint}
    
    return env_params, model_params, optimizer_params, trainer_params
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MVMoE: Multi-Task Vehicle Routing Solver with Mixture-of-Experts")
    # env_params
    parser.add_argument('--problem', type=str, default="Train_ALL", choices=["Train_ALL", "CVRP", "OVRP", "VRPB", "VRPL", "VRPTW", "OVRPTW",
                                                                             "OVRPB", "OVRPL", "VRPBL", "VRPBTW", "VRPLTW",
                                                                             "OVRPBL", "OVRPBTW", "OVRPLTW", "VRPBLTW", "OVRPBLTW"])
    parser.add_argument('--problem_size', type=int, default=100)
    parser.add_argument('--pomo_size', type=int, default=100, help="the number of start node, should <= problem size")
    
    # model_params
    parser.add_argument('--model_type', type=str, default="MOE", choices=["SINGLE", "MTL_ET", "MOE", "MOE_LIGHT"])
    parser.add_argument('--embedding_dim', type=int, default=128)
    parser.add_argument('--sqrt_embedding_dim', type=float, default=128**(1/2))
    parser.add_argument('--encoder_layer_num', type=int, default=6, help="the number of MHA in encoder")
    parser.add_argument('--decoder_layer_num', type=int, default=1, help="the number of MHA in decoder")
    parser.add_argument('--qkv_dim', type=int, default=16)
    parser.add_argument('--head_num', type=int, default=8)
    parser.add_argument('--logit_clipping', type=float, default=10)
    parser.add_argument('--ff_hidden_dim', type=int, default=512)
    parser.add_argument('--num_experts', type=int, default=4, help="the number of FFN in a MOE layer")
    parser.add_argument('--eval_type', type=str, default="argmax", choices=["argmax", "softmax"])
    parser.add_argument('--norm', type=str, default="instance", choices=["batch", "batch_no_track", "instance", "layer", "rezero", "none"])
    parser.add_argument('--norm_loc', type=str, default="norm_last", choices=["norm_first", "norm_last"], help="whether conduct normalization before MHA/FFN/MOE")
    parser.add_argument('--topk', type=int, default=2, help="how many experts (on average) to route for each input")
    parser.add_argument('--expert_loc', type=str, nargs='+', default=['Enc0', 'Enc1', 'Enc2', 'Enc3', 'Enc4', 'Enc5', 'Dec'], help="where to use MOE")
    parser.add_argument('--routing_level', type=str, default="node", choices=["node", "instance", "problem"], help="routing level for MOE")
    parser.add_argument('--routing_method', type=str, default="input_choice", choices=["input_choice", "expert_choice", "soft_moe", "random"], help="only for token-level and instance-level routing")
    parser.add_argument('--use_retention_decoder', action='store_true',
                        help="enable RetNet-style route memory inside the decoder")
    parser.add_argument('--retention_layer_num', type=int, default=1,
                        help="number of route-retention layers in the decoder")
    parser.add_argument('--retention_decay', type=float, default=0.9,
                        help="retention memory decay used by the decoder")
    parser.add_argument('--use_retention_encoder', action='store_true',
                        help="replace global refinement attention layers with orderless parallel retention in the encoder (O(N·d²) instead of O(N²))")
    parser.add_argument('--refinement_layer_num', type=int, default=2,
                        help="number of global refinement layers after U-Net encoder (attention or retention depending on --use_retention_encoder)")
    parser.add_argument('--use_dtm', action='store_true',
                        help="enable Dynamic Task Memory: per-step task conditioning via CrossAttn(E_task, S_global) instead of static multi_level_context")
    parser.add_argument('--use_spatial_decay', action='store_true',
                        help="enable Spatial-Semantic Decay Kernel in encoder retention: D[i,j]=exp(-λ·f(coord_i,coord_j,...)) instead of D=1")
    parser.add_argument('--encoder_type', type=str, default='unet',
                        choices=['unet', 'retention'],
                        help="'unet': original U-Net encoder (default, backward compatible); "
                             "'retention': flat RetentionOnlyEncoder — O(N·d²) end-to-end, "
                             "recommended for large N (200/500/1000). "
                             "When encoder_type=retention, --refinement_layer_num is ignored "
                             "and --encoder_layer_num controls the number of retention layers.")

    # optimizer_params
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-6)
    parser.add_argument('--milestones', type=int, nargs='+', default=[4501, 5580, 5590, 5650, 5700, 5710, 5720, 5730, 5740,  5750, 5760, 5770, 5780, 5790, 5800], help='when to decay lr')
    parser.add_argument('--gamma', type=float, default=0.1, help='new_lr = lr * gamma')

    # trainer_params
    parser.add_argument('--epochs', type=int, default=5000, help="total training epochs")
    parser.add_argument('--train_episodes', type=int, default=20000, help="the num. of training instances per epoch")
    parser.add_argument('--train_batch_size', type=int, default=64*2)
    parser.add_argument('--validation_interval', type=int, default=50)
    parser.add_argument('--model_save_interval', type=int, default=50)
    parser.add_argument('--checkpoint', type=str, default=None)

    # settings (e.g., GPU)
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--log_dir', type=str, default="./results")
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--gpu_id', type=int, default=2)
    parser.add_argument('--occ_gpu', type=float, default=0., help="occupy (X)% GPU memory in advance, please use sparingly.")

    args = parser.parse_args()
    pp.pprint(vars(args))
    env_params, model_params, optimizer_params, trainer_params = args2dict(args)
    seed_everything(args.seed)

    if args.problem == "ALL" and args.model_type == "Single":
        assert False, "Cannot solve multiple problems with Single model, please use MTL/MOE/MOE_LIGHT instead."

    # set log & gpu
    torch.set_printoptions(threshold=1000000)
    process_start_time = datetime.now(pytz.timezone("Asia/Singapore"))
    args.log_path = os.path.join(args.log_dir, process_start_time.strftime("%Y%m%d_%H%M%S"))
    print(">> Log Path: {}".format(args.log_path))
    if not os.path.exists(args.log_path):
        os.makedirs(args.log_path)
    if not args.no_cuda and torch.cuda.is_available():
        occumpy_mem(args) if args.occ_gpu != 0. else print(">> No occupation needed")
        args.device = torch.device('cuda', args.gpu_id)
        torch.cuda.set_device(args.gpu_id)
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
    else:
        args.device = torch.device('cpu')
        torch.set_default_tensor_type('torch.FloatTensor')
    print(">> USE_CUDA: {}, CUDA_DEVICE_NUM: {}".format(not args.no_cuda, args.gpu_id))

    # start training
    print(">> Start {} Training using {} Model ...".format(args.problem, args.model_type))
    trainer = Trainer(args=args, env_params=env_params, model_params=model_params, optimizer_params=optimizer_params, trainer_params=trainer_params)
    trainer.run()
    print(">> Finish {} Training using {} Model ...".format(args.problem, args.model_type))