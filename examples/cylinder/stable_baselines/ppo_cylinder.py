import stable_baselines3 as sb3
import hydrogym as hgym
import numpy as np
from stable_baselines3.common.callbacks import CheckpointCallback
import os
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import wandb



save_dir = "models"
os.makedirs(save_dir, exist_ok=True)

checkpoint_callback = CheckpointCallback(
    save_freq=1000,  
    save_path=save_dir,
    name_prefix="sac_cylinder2D"
)

class RenderCallback(BaseCallback):
    def _on_step(self) -> bool:
        self.training_env.render(mode='human')  
        return True  
    
class LoggingCallback(BaseCallback):
    def __init__(self, project_name="Cylinder2D_hydrogym", run_name="experiment_2"):
        super().__init__()
        wandb.init(project=project_name, name=run_name, sync_tensorboard=True)

    def _on_step(self) -> bool:
        
        action = self.locals["actions"]
        reward = self.locals["rewards"]

        
        wandb.log({
            "action_mean": np.mean(action),  
            "reward_mean": np.mean(reward),  
            "step": self.num_timesteps
        })

        return True 

    def _on_training_end(self) -> None:
        wandb.finish()

callback_list = [checkpoint_callback,LoggingCallback()]


precomputed_data = "../output"
env_config = {
    "flow": hgym.firedrake.RotaryCylinder,
    "flow_config": {
        "Re" :100,
        "restart": f"{precomputed_data}/checkpoint.h5",
        "mesh":'medium',
        "velocity_order":1
    },
    "solver_config":{
        "dt":0.01,
    },
    "solver": hgym.firedrake.SemiImplicitBDF,
}
env = hgym.FlowEnv(env_config,render_mode='human')
model = sb3.SAC("MlpPolicy",env=env,verbose=1,batch_size=16,buffer_size=1000,learning_rate=0.001,device='cuda')
model.learn(total_timesteps=1000000,callback=callback_list)
