import numpy as np
import matplotlib.pyplot as plt



def generate_trajectory(num_points=200):

    t = np.linspace(0,10,num_points)


    # 加一点随机变化
    radius = np.random.uniform(0.8,1.2)


    x = radius*np.sin(t)

    y = radius*np.cos(t)

    z = 0.1*t + np.random.randn()*0.05



    vx=np.gradient(x)

    vy=np.gradient(y)

    vz=np.gradient(z)



    roll=np.zeros_like(t)

    pitch=np.zeros_like(t)

    yaw=0.1*t



    state=np.stack(
        [
            x,
            y,
            z,
            vx,
            vy,
            vz,
            roll,
            pitch,
            yaw
        ],
        axis=1
    )


    return state





def generate_dataset(num_trajectories=1000):

    dataset=[]


    for i in range(num_trajectories):

        traj=generate_trajectory()

        dataset.append(traj)


    return np.array(dataset)




if __name__=="__main__":


    data=generate_dataset(1000)


    print("dataset shape:")

    print(data.shape)



    np.save(
    "data/trajectory.npy",
    data
    )


    print("saved!")
