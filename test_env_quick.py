from greenhouse.env import LettuceGreenHouse
import numpy as np

env = LettuceGreenHouse(growing_days=1, model_type='euler', testing='deterministic')

# Initialize environment (call reset to set initial state) 
#Ortamı başlatın (başlangıç ​​durumunu ayarlamak için reset fonksiyonunu çağırın)
obs, _ = env.reset()

u_max = env.action_space.high
action = np.array([0.0, 0.0, float(u_max[2])])

print('Initial state:', obs)
for i in range(10):
    obs, r, done, trunc, info = env.step(action)
    print(f'step {i+1}: temp={obs[2]:.3f}, reward={r:.3f}')
    if done or trunc:
        break
