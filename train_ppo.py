import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
import numpy as np

# Samuel'in reposundaki ortamı içeri aktarıyoruz.
# Dosya yollarının mpcrl-greenhouse içindeki sınıf adına göre doğru olduğundan emin ol.
from greenhouse.env import LettuceGreenHouse

def make_env():
    # Çevreyi başlatan fonksiyon. Gerekli parametreler (örneğin time_steps_per_day) buraya eklenebilir.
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
    # Daha hızlı demo için paralel ortam sayısını ve toplam eğitim süresini sınırlıyoruz.
    num_cpu = 4
    # Episode ödüllerini TensorBoard'a düzgün yazdırmak için VecMonitor kullanıyoruz.
    vec_env = VecMonitor(SubprocVecEnv([make_env() for i in range(num_cpu)]))

    print("Paralel ortamlar kuruldu, model yükleniyor...")

    # PPO modelini tanımlıyoruz
    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        learning_rate=3e-4,
        ent_coef=0.05, # <-- Ajanı risk almaya ve keşfetmeye zorlar
        tensorboard_log="./ppo_greenhouse_tensorboard/"
    )

    # Eğitimi başlat
    print("Eğitim başlıyor...")
    model.learn(total_timesteps=200000)

    # Ağırlıkları kaydet
    model.save("ppo_greenhouse_model")
    print("Model başarıyla eğitildi ve ppo_greenhouse_model.zip olarak kaydedildi!")
