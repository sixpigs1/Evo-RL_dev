def test_native_record_dry_run_parses_bimanual_options_without_hardware(monkeypatch, tmp_path):
    from evo_rlt.adapters.lerobot.record import backend
    from evo_rlt.adapters.lerobot.record.cli import main

    def unexpected_hardware(*args, **kwargs):
        raise AssertionError("Recording dry-run must not construct hardware")

    monkeypatch.setattr(backend, "make_robot_from_config", unexpected_hardware)
    data = tmp_path / "recording"
    main([
        "--robot.type=bi_so_follower",
        "--robot.id=calibrated_follower",
        "--robot.left_arm_config.port=/dev/left",
        "--robot.right_arm_config.port=/dev/right",
        "--robot.left_arm_config.use_degrees=true",
        "--robot.right_arm_config.use_degrees=true",
        "--teleop.type=bi_so_leader",
        "--teleop.left_arm_config.port=/dev/leader-left",
        "--teleop.right_arm_config.port=/dev/leader-right",
        "--dataset.repo_id=local/rlt",
        f"--dataset.root={data}",
        "--dataset.single_task=Fold the towel",
        "--dataset.push_to_hub=false",
        "--enable_episode_outcome_labeling=true",
        "--require_episode_success_label=true",
        "--dry_run=true",
    ])
    assert not data.exists()


def test_deploy_dry_run_uses_policy_image_features(monkeypatch, tmp_path, capsys):
    import sys
    from types import SimpleNamespace

    from evo_rlt.adapters.lerobot import deploy
    from evo_rlt.adapters.lerobot.policies.configuration_rlt_ac import ChunkACPolicyConfig

    checkpoint = tmp_path / "policy"
    checkpoint.mkdir()
    policy = ChunkACPolicyConfig(device="cpu", action_dim=1, camera_keys=["front"])
    policy.validate_features()
    policy.save_pretrained(checkpoint)
    monkeypatch.setattr(
        deploy,
        "make_robot_from_config",
        lambda config: SimpleNamespace(
            observation_features={"front": (224, 224, 3)}, action_features={"joint.pos": float}
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lerobot-rlt-deploy",
            "--robot.type=so101_follower",
            "--robot.port=/dev/rlt",
            f"--policy.path={checkpoint}",
            "--task=smoke",
            "--dry_run=true",
        ],
    )
    deploy.main()
    assert "observation.images.front" in capsys.readouterr().out
