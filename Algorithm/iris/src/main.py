import hydra
from omegaconf import DictConfig

from trainer import Trainer


@hydra.main(config_path="/home/syk/workspace/dreamerv3-torch/configs", config_name="train_iris")
def main(cfg: DictConfig):
    trainer = Trainer(cfg)
    trainer.run()


if __name__ == "__main__":
    main()
