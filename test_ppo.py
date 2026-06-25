import os

from stable_baselines3 import PPO
import numpy as np
import matplotlib.pyplot as plt

# Sunumda kullanılacak test ortamını yüklüyoruz
from greenhouse.env import LettuceGreenHouse

# Tek bir günlük senaryo ile kontrollü test başlatıyoruz
env = LettuceGreenHouse(
    growing_days=1,
    model_type="continuous",
    disturbance_profiles_type="single",
    noisy_disturbance=False, # Grafiklerin daha net okunması için testte gürültüyü kapatıyoruz
    testing="none",
    clip_action_variation=True,
)

# Eğitilmiş PPO modelini yüklüyoruz
print("Eğitilmiş PPO modeli yükleniyor...")
model_name = os.environ.get("PPO_MODEL", "ppo_finetune_fix_10000")
model = PPO.load(model_name)

obs, info = env.reset()
done = False
truncated = False

# Grafiklerde göstereceğimiz seriler
sicakliklar = []
hedef_sicakliklar = []
isitici_hareketleri = []
fan_hareketleri = []

print("1 Günlük test simülasyonu başlıyor...")

# Ana simülasyon döngüsü
while not (done or truncated):
    # Ajan gözlemi değerlendirip deterministik karar veriyor
    action, _states = model.predict(obs, deterministic=True)
    
    # Seçilen karar ortamda uygulanıyor
    obs, reward, done, truncated, info = env.step(action)
    
    # Sıcaklık ve eylem geçmişini kaydediyoruz
    sicakliklar.append(float(obs[2]))
    hedef_sicakliklar.append(24.0)
    
    fan_hareketleri.append(float(action[1]))
    isitici_hareketleri.append(float(action[2]))

print("Simülasyon tamamlandı. Grafikler hazırlanıyor...")

# --- SUNUM GRAFİKLERİ ---
plt.figure(figsize=(12, 8))

# 1. Grafik: Sıcaklık takibi
plt.subplot(2, 1, 1)
plt.plot(sicakliklar, label="Sera İç Sıcaklığı (°C)", color="red", linewidth=2)
plt.plot(hedef_sicakliklar, label="Hedef Sıcaklık (24°C)", color="green", linestyle="--")
plt.title("PPO Ajanı: Sıcaklık Kontrolü")
plt.ylabel("Sıcaklık (°C)")
plt.legend()
plt.grid(True)

# 2. Grafik: Eylem/enerji kullanımı
plt.subplot(2, 1, 2)
plt.plot(isitici_hareketleri, label="Isıtıcı Gücü", color="orange")
plt.plot(fan_hareketleri, label="Fan / Havalandırma", color="blue")
plt.title("PPO Ajanı: Enerji Tüketimi (Eylemler)")
plt.xlabel("Zaman Adımı")
plt.ylabel("Uygulanan Güç")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("ppo_test_sonuclari.png")  # Sunum için çıktıyı dosyaya kaydediyoruz
plt.show()  # Grafiği ekranda gösteriyoruz
