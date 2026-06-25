import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from greenhouse.env import LettuceGreenHouse


def make_env():
    def _init():
        env = LettuceGreenHouse(
            growing_days=1,
            model_type="continuous",
            disturbance_profiles_type="single",
            noisy_disturbance=True,
            testing="none",
            clip_action_variation=True,
        )
        return env

    return _init


if __name__ == '__main__':
    # Kısa fine-tune: hızlı demo için varsayılan adım sayısını düşürüyoruz.
    timesteps = int(os.environ.get('FINETUNE_STEPS', 10000))
    num_cpu = int(os.environ.get('FINETUNE_CPUS', 4))

    # Fine-tune sırasında da episode istatistiklerini kaydediyoruz.
    vec_env = VecMonitor(SubprocVecEnv([make_env() for _ in range(num_cpu)]))

    model_path = os.environ.get('FINETUNE_MODEL', 'ppo_greenhouse_model')
    save_name = f'ppo_finetune_fix_{timesteps}'

    if os.path.exists(model_path + '.zip'):
        print(f'Yüklüyor: {model_path}.zip')
        model = PPO.load(model_path, env=vec_env, verbose=1)
        # Loaded model keeps its previous hyperparameters; bump exploration explicitly for fine-tuning.
        model.ent_coef = 0.1
    else:
        print('Kayıtlı model bulunamadı, yeni model oluşturulacak.')
        model = PPO(
            'MlpPolicy',
            vec_env,
            verbose=1,
            learning_rate=3e-4,
            ent_coef=0.1,
            tensorboard_log='./ppo_greenhouse_tensorboard/'
        )

    print(f'Fine-tune başlıyor: {timesteps} adım')
    model.learn(total_timesteps=timesteps)

    model.save(save_name)
    print(f'Fine-tune bitti, model kaydedildi: {save_name}.zip')
