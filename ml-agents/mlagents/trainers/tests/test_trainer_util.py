import pytest
import io
import os
import yaml
from unittest.mock import patch

from mlagents.trainers.trainer import TrainerFactory
from mlagents.trainers.cli_utils import load_config, _load_config
from mlagents.trainers.ppo.trainer import PPOTrainer
from mlagents.trainers.exception import TrainerConfigError, UnityTrainerException
from mlagents.trainers.settings import RunOptions, TrainerSettings
from mlagents.trainers.tests.dummy_config import ppo_dummy_config
from mlagents.trainers.environment_parameter_manager import EnvironmentParameterManager
from mlagents.trainers.directory_utils import (
    validate_existing_directories,
    setup_init_path,
)


@pytest.fixture
def dummy_config():
    return RunOptions(behaviors={"testbrain": ppo_dummy_config()})


@patch("mlagents_envs.base_env.BehaviorSpec")
def test_initialize_ppo_trainer(BehaviorSpecMock, dummy_config):
    brain_name = "testbrain"
    training_behaviors = {"testbrain": BehaviorSpecMock()}
    output_path = "results_dir"
    train_model = True
    load_model = False
    seed = 11
    expected_reward_buff_cap = 1

    base_config = dummy_config.behaviors
    expected_config = ppo_dummy_config()

    def mock_constructor(
        self,
        brain,
        reward_buff_cap,
        trainer_settings,
        training,
        load,
        p_seed,
        artifact_path,
    ):
        assert brain == brain_name
        assert trainer_settings == expected_config
        assert reward_buff_cap == expected_reward_buff_cap
        assert training == train_model
        assert load == load_model
        assert p_seed == seed
        assert artifact_path == os.path.join(output_path, brain_name)

    with patch.object(PPOTrainer, "__init__", mock_constructor):
        trainer_factory = TrainerFactory(
            trainer_config=base_config,
            output_path=output_path,
            train_model=train_model,
            load_model=load_model,
            seed=seed,
            param_manager=EnvironmentParameterManager(),
        )
        trainers = {}
        for brain_name in training_behaviors.keys():
            trainers[brain_name] = trainer_factory.generate(brain_name)
        assert "testbrain" in trainers
        assert isinstance(trainers["testbrain"], PPOTrainer)


def test_handles_no_config_provided():
    """
    Make sure the trainer setup handles no configs provided at all.
    """
    brain_name = "testbrain"
    no_default_config = RunOptions().behaviors
    # Pretend this was created without a YAML file
    no_default_config.set_config_specified(False)

    trainer_factory = TrainerFactory(
        trainer_config=no_default_config,
        output_path="output_path",
        train_model=True,
        load_model=False,
        seed=42,
        param_manager=EnvironmentParameterManager(),
    )
    trainer_factory.generate(brain_name)


def test_load_config_missing_file():
    with pytest.raises(TrainerConfigError):
        load_config("thisFileDefinitelyDoesNotExist.yaml")


def test_load_config_valid_yaml():
    file_contents = """
this:
  - is fine
    """
    fp = io.StringIO(file_contents)
    res = _load_config(fp)
    assert res == {"this": ["is fine"]}


def test_load_config_invalid_yaml():
    file_contents = """
you:
  - will
- not
  - parse
    """
    with pytest.raises(TrainerConfigError):
        fp = io.StringIO(file_contents)
        _load_config(fp)


def test_existing_directories(tmp_path):
    output_path = os.path.join(tmp_path, "runid")
    # Test fresh new unused path - should do nothing.
    validate_existing_directories(output_path, False, False)
    # Test resume with fresh path - should throw an exception.
    with pytest.raises(UnityTrainerException):
        validate_existing_directories(output_path, True, False)

    # make a directory
    os.mkdir(output_path)
    # Test try to train w.o. force, should complain
    with pytest.raises(UnityTrainerException):
        validate_existing_directories(output_path, False, False)
    # Test try to train w/ resume - should work
    validate_existing_directories(output_path, True, False)
    # Test try to train w/ force - should work
    validate_existing_directories(output_path, False, True)

    # Test initialize option
    init_path = os.path.join(tmp_path, "runid2")
    with pytest.raises(UnityTrainerException):
        validate_existing_directories(output_path, False, True, init_path)
    os.mkdir(init_path)
    # Should pass since the directory exists now.
    validate_existing_directories(output_path, False, True, init_path)


@pytest.mark.parametrize("dir_exists", [True, False])
def test_setup_init_path(tmpdir, dir_exists):
    """

    :return:
    """
    init_path = os.path.join(
        "{}",
        "test_setup_init_path_results",
        "test_run_id",
        "MediumWallJump",
        "checkpoint.pt",
    )
    test_yaml = f"""
    behaviors:
        BigWallJump:
            init_path: BigWallJump-6540981.pt #full path
            trainer_type: ppo
        MediumWallJump:
            init_path: {init_path}
            trainer_type: ppo
        SmallWallJump:
            trainer_type: ppo
    checkpoint_settings:
        run_id: test_run_id
        initialize_from: test_run_id
    """.format(
        tmpdir
    )
    run_options = RunOptions.from_dict(yaml.safe_load(test_yaml))
    if dir_exists:
        init_path = tmpdir.mkdir("test_setup_init_path_results").mkdir("test_run_id")
        big = init_path.mkdir("BigWallJump").join("BigWallJump-6540981.pt")
        big.write("content")
        med = init_path.mkdir("MediumWallJump").join("checkpoint.pt")
        med.write("content")
        small = init_path.mkdir("SmallWallJump").join("checkpoint.pt")
        small.write("content")

        setup_init_path(run_options.behaviors, init_path)
        assert run_options.behaviors["BigWallJump"].init_path == big
        assert run_options.behaviors["MediumWallJump"].init_path == med
        assert run_options.behaviors["SmallWallJump"].init_path == small
    else:
        # don't make dirs and fail
        with pytest.raises(UnityTrainerException):
            setup_init_path(
                run_options.behaviors, run_options.checkpoint_settings.maybe_init_path
            )


def _write_checkpoint(init_dir, behavior_name, file_name="checkpoint.pt"):
    os.makedirs(os.path.join(init_dir, behavior_name), exist_ok=True)
    with open(os.path.join(init_dir, behavior_name, file_name), "w") as f:
        f.write("content")


def _make_trainer_factory(tmp_path, run_options, init_dir, load_model=False):
    return TrainerFactory(
        trainer_config=run_options.behaviors,
        output_path=os.path.join(str(tmp_path), "new_run"),
        train_model=True,
        load_model=load_model,
        seed=42,
        param_manager=EnvironmentParameterManager(),
        init_path=init_dir,
    )


@pytest.mark.parametrize("use_default_settings", [True, False])
def test_initialize_from_behavior_not_in_config(tmp_path, use_default_settings):
    """
    --initialize-from must also apply to behaviors that are not listed under
    `behaviors`: those configured by `default_settings`, or by the built-in defaults
    when no config file is given. They only enter the trainer config when they
    connect, after learn.py has called setup_init_path.
    """
    TrainerSettings.default_override = None
    try:
        init_dir = os.path.join(str(tmp_path), "old_run")
        if use_default_settings:
            run_options = RunOptions.from_dict(
                {
                    "default_settings": {"trainer_type": "ppo"},
                    "behaviors": {
                        "Listed": {"trainer_type": "ppo", "init_path": "Listed-5.pt"}
                    },
                }
            )
            _write_checkpoint(init_dir, "Listed", "Listed-5.pt")
        else:
            run_options = RunOptions()
            run_options.behaviors.set_config_specified(False)
        _write_checkpoint(init_dir, "Unlisted")
        # learn.py sets up init_path for the behaviors known at startup
        setup_init_path(run_options.behaviors, init_dir)

        trainer_factory = _make_trainer_factory(tmp_path, run_options, init_dir)
        trainer = trainer_factory.generate("Unlisted")
        expected = os.path.join(init_dir, "Unlisted", "checkpoint.pt")
        assert trainer.trainer_settings.init_path == expected
        assert trainer.model_saver.initialize_path == expected

        if use_default_settings:
            # A listed behavior keeps the full path learn.py set up
            trainer = trainer_factory.generate("Listed")
            expected = os.path.join(init_dir, "Listed", "Listed-5.pt")
            assert trainer.trainer_settings.init_path == expected
            # Each behavior gets its own copy of the default settings
            assert TrainerSettings.default_override.init_path is None

        # A behavior that is not in the old run is trained from scratch, with a
        # warning, as before.
        with patch("mlagents.trainers.directory_utils.logger.warning") as warning:
            trainer = trainer_factory.generate("NewBehavior")
        warning.assert_called_once()
        assert "NewBehavior" in warning.call_args[0][0]
        assert trainer.trainer_settings.init_path is None
        assert trainer.model_saver.initialize_path is None
    finally:
        TrainerSettings.default_override = None


def test_initialize_from_init_path_in_default_settings(tmp_path):
    """
    An init_path given in default_settings is expanded for each behavior, and must
    exist.
    """
    TrainerSettings.default_override = None
    try:
        init_dir = os.path.join(str(tmp_path), "old_run")
        run_options = RunOptions.from_dict(
            {"default_settings": {"trainer_type": "ppo", "init_path": "custom.pt"}}
        )
        _write_checkpoint(init_dir, "Unlisted", "custom.pt")
        setup_init_path(run_options.behaviors, init_dir)

        trainer_factory = _make_trainer_factory(tmp_path, run_options, init_dir)
        trainer = trainer_factory.generate("Unlisted")
        expected = os.path.join(init_dir, "Unlisted", "custom.pt")
        assert trainer.trainer_settings.init_path == expected
        assert trainer.model_saver.initialize_path == expected
        assert TrainerSettings.default_override.init_path == "custom.pt"

        with pytest.raises(UnityTrainerException):
            trainer_factory.generate("NoCheckpoint")
    finally:
        TrainerSettings.default_override = None


def test_initialize_from_ignored_when_resuming(tmp_path):
    TrainerSettings.default_override = None
    try:
        init_dir = os.path.join(str(tmp_path), "old_run")
        run_options = RunOptions.from_dict(
            {"default_settings": {"trainer_type": "ppo"}}
        )
        _write_checkpoint(init_dir, "Unlisted")

        trainer_factory = _make_trainer_factory(
            tmp_path, run_options, init_dir, load_model=True
        )
        trainer = trainer_factory.generate("Unlisted")
        assert trainer.trainer_settings.init_path is None
        assert trainer.model_saver.initialize_path is None
    finally:
        TrainerSettings.default_override = None
