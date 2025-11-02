"""
Train a diffusion model on images.
"""
import os
import sys
import argparse
sys.path.append("..")
sys.path.append(".")
from content.drive.MyDrive.ATIA.guided_diffusion import dist_util, logger #type: ignore
from content.drive.MyDrive.ATIA.guided_diffusion.resample import create_named_schedule_sampler #type: ignore
from content.drive.MyDrive.ATIA.guided_diffusion.LungLoader import MyImageDataset #type: ignore
from content.drive.MyDrive.ATIA.guided_diffusion.script_util import ( #type: ignore
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
    add_dict_to_argparser,
)
import torch as th
from content.drive.MyDrive.ATIA.guided_diffusion.train_util import TrainLoop #type: ignore




if __name__ == "__main__":
    # Define all args explicitly
    args = argparse.Namespace(data_dir="/content/combined/combined/",
            schedule_sampler='uniform',
            lr=0.0001, 
            weight_decay=0.0,
            lr_anneal_steps=0,
            batch_size=32,
            microbatch=-1,
            ema_rate=0.9999,
            log_interval=50,
            save_interval=500,
            resume_checkpoint='',
            use_fp16=True,
            fp16_scale_growth=0.001,
            image_size=128,
            num_channels=64,
            num_res_blocks=1,
            num_heads=4,
            num_heads_upsample=-1,
            num_head_channels=-1,
            attention_resolutions='16,8',
            channel_mult='',
            dropout=0.0,
            class_cond=False,
            use_checkpoint=False,
            use_scale_shift_norm=True,
            resblock_updown=False,
            use_new_attention_order=False,
            learn_sigma=False,
            diffusion_steps=1000,
            noise_schedule='linear',
            timestep_respacing='',
            use_kl=False,
            predict_xstart=False,
            rescale_timesteps=False,
            rescale_learned_sigmas=False,
            use_compile=False)  # Enable torch.compile
    
    # Setup device - use GPU if available for better torch.compile performance
    if th.cuda.is_available() and not os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
        device = th.device('cuda')
        print(f"Using GPU: {th.cuda.get_device_name()}")
    else:
        device = th.device('cpu')
        print("Using CPU (torch.compile may be slower)")
    dist_util.setup_dist()
    logger.configure()
    logger.configure(format_strs=['stdout', 'log', 'csv', 'tensorboard'])

    
        
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    # Add parameter count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size (MB): {total_params * 2 / 1024 / 1024:.1f}")  # fp16 = 2 bytes per param
    print(dist_util.dev())
    model.to(dist_util.dev())
    
    
    # Apply torch.compile for speedup
    if hasattr(args, 'use_compile') and args.use_compile:
        print("Compiling model with torch.compile...")
        try:
            # Use 'reduce-overhead' mode for training speedup
            model = th.compile(model, mode='reduce-overhead')
            print("Model successfully compiled!")
        except Exception as e:
            print(f"torch.compile failed: {e}")
            print("Continuing without compilation...")
            
    schedule_sampler = create_named_schedule_sampler(args.schedule_sampler, diffusion, maxt=1000)


    logger.log("creating data loader...")
    ds = MyImageDataset(args.data_dir, data_split="train", is_text_file=True, augmentation=True)
    dataloader = th.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    data = iter(dataloader)
    
    logger.log("creating validation data loader...")
    val_ds = MyImageDataset(args.data_dir, data_split="val", is_text_file=True)
    val_dataloader = th.utils.data.DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=1,
        pin_memory=True,
    )
    val_data = iter(val_dataloader)
    
    logger.log("training...")
    TrainLoop(
        model=model,
        diffusion=diffusion,
        classifier=None,
        data=data,
        dataloader=dataloader,
        batch_size=args.batch_size,
        microbatch=args.microbatch,
        lr=args.lr,
        ema_rate=args.ema_rate,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        resume_checkpoint=args.resume_checkpoint,
        use_fp16=args.use_fp16,
        fp16_scale_growth=args.fp16_scale_growth,
        schedule_sampler=schedule_sampler,
        weight_decay=args.weight_decay,
        lr_anneal_steps=args.lr_anneal_steps,
        val_data=val_data,
        val_dataloader=val_dataloader,
    ).run_loop()