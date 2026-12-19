import dataclasses
import functools
import logging
import platform
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import optax
import swanlab
import tqdm_loggable.auto as tqdm

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders

if __package__:
    from scripts.open_loop.train_eval import TrainEvaluator
else:
    from open_loop.train_eval import TrainEvaluator


def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def init_swanlab(config: _config.TrainConfig, *, resuming: bool, enabled: bool = True):
    """Initialize SwanLab logging."""
    if not enabled:
        swanlab.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")
    if resuming:
        run_id = (ckpt_dir / "swanlab_id.txt").read_text().strip()
        swanlab.init(id=run_id, resume="must", project=config.project_name)
    else:
        swanlab.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "swanlab_id.txt").write_text(swanlab.get_run().id)


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


@at.typecheck
def init_train_state(
    config: _config.TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh, *, resume: bool
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            # This will produce an error if the partial params are not a subset of the state.
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Convert frozen params to bfloat16.
        params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize the train state and mix in the partial params.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),  # donate the partial params buffer.
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions
    ):
        chunked_loss = model.compute_loss(rng, observation, actions, train=True)
        return jnp.mean(chunked_loss)

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    loss, grads = nnx.value_and_grad(loss_fn, argnums=diff_state)(model, train_rng, observation, actions)

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params
            ),
        )

    # Filter out params that aren't kernels.
    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info = {
        "loss": loss,
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
    }
    return new_state, info


def prepare_config(config: _config.TrainConfig) -> _config.TrainConfig:
    """Only opt-in HEX resumes use the extended schedule; never mutate the preset."""
    if not config.extend_to_300k:
        return config
    if config.name != "pi05_hex_fold_towel" or not config.resume or not config.open_loop_eval:
        raise ValueError("--extend-to-300k requires pi05_hex_fold_towel, --resume and open-loop evaluation")
    if config.ema_decay is not None or not isinstance(config.optimizer, _optimizer.AdamW):
        raise ValueError("Expected the original HEX AdamW optimizer without EMA")
    if not isinstance(config.lr_schedule, _optimizer.CosineDecaySchedule) or config.lr_schedule.decay_steps != 30_000:
        raise ValueError("Expected the original 30k cosine schedule")
    schedule = _optimizer.ResumeCosineDecaySchedule(original_schedule=config.lr_schedule)
    if config.num_train_steps not in (config.lr_schedule.decay_steps, schedule.total_steps):
        raise ValueError("Conflicting --num-train-steps for --extend-to-300k")
    return dataclasses.replace(config, lr_schedule=schedule, num_train_steps=schedule.total_steps)


def main(config: _config.TrainConfig):
    config = prepare_config(config)
    init_logging()
    if config.extend_to_300k and not config.checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Missing HEX run directory: {config.checkpoint_dir}")
    logging.info(f"Running on: {platform.node()}")

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    evaluator = None
    if config.open_loop_eval:
        if jax.process_count() != 1:
            raise ValueError("Open-loop evaluation requires single-process JAX training")
        if not isinstance(config.data, _config.LeRobotHexDataConfig) or not config.model.pi05:
            raise ValueError("Open-loop evaluation requires HEX pi0.5")
        # Orbax also emits INFO via absl, so filter by source on the console handler.
        logging.getLogger().handlers[0].addFilter(
            lambda record: record.levelno >= logging.WARNING or "/orbax/" not in record.pathname
        )
        evaluator = TrainEvaluator(config)

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=None if evaluator else config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    if config.extend_to_300k and not resuming:
        raise FileNotFoundError(f"No resumable checkpoint in {config.checkpoint_dir}")
    if evaluator:
        evaluator.initialize(require_best_at=checkpoint_manager.latest_step() if config.extend_to_300k else None)
    init_swanlab(config, resuming=resuming, enabled=config.wandb_enabled)

    data_loader = _data_loader.create_data_loader(
        config,
        sharding=data_sharding,
        shuffle=True,
    )
    data_iter = iter(data_loader)
    batch = next(data_iter)
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    # Log images from first batch to sanity check.
    images_to_log = [
        swanlab.Image(np.concatenate([np.array(img[i]) for img in batch[0].images.values()], axis=1))
        for i in range(min(5, len(next(iter(batch[0].images.values())))))
    ]
    swanlab.log({"camera_views": images_to_log}, step=0)

    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")

    if resuming:
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, data_loader)

    start_step = int(train_state.step)
    extended_lr = None
    if config.extend_to_300k:
        schedule = config.lr_schedule
        if not schedule.original_schedule.decay_steps <= start_step <= config.num_train_steps:
            raise ValueError(f"Expected 30k to 300k completed updates, got {start_step}")
        extended_lr = schedule.create()
        logging.info(
            "[Resume] Latest=%d | Updates=%d/%d | Remaining=%d | LR=%.6e | Peak=%.6e | End=%.6e",
            checkpoint_manager.latest_step(),
            start_step,
            config.num_train_steps,
            config.num_train_steps - start_step,
            extended_lr(start_step),
            schedule.resume_peak_lr,
            schedule.end_lr,
        )

    def evaluate(step):
        with sharding.set_mesh(mesh):
            metrics = evaluator.evaluate(train_state, step)
        if config.wandb_enabled:
            swanlab.log({f"eval/{key}": value for key, value in metrics.items()}, step=step)

    if evaluator and resuming:
        latest = checkpoint_manager.latest_step()
        if not evaluator.completed(latest):
            evaluate(latest)

    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    pbar = tqdm.tqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )

    infos = []
    for step in pbar:
        with sharding.set_mesh(mesh):
            train_state, info = ptrain_step(train_rng, train_state, batch)
        infos.append(info)
        if step % config.log_interval == 0:
            stacked_infos = common_utils.stack_forest(infos)
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
            info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items())
            if extended_lr is not None:
                # Log the LR of this update, not the mean over the last logging interval.
                reduced_info["learning_rate"] = float(extended_lr(step))
                info_str += f", learning_rate={reduced_info['learning_rate']:.6e}"
            pbar.write(f"Step {step}: {info_str}")
            swanlab.log(reduced_info, step=step)
            infos = []
        batch = next(data_iter)

        if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)
            if evaluator:
                checkpoint_manager.wait_until_finished()
                logging.info("[Checkpoint] Saved step %d", step)
                evaluate(step)
                if step < config.num_train_steps - 1:
                    logging.info("[Train] Resuming training")

    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()

    if config.wandb_enabled:
        swanlab.finish()


if __name__ == "__main__":
    main(_config.cli())
