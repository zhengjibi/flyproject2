import numpy as np
import torch
from torch.utils.data import Dataset



class QuadrotorDataset(Dataset):

    def __init__(
            self,
            data_path,
            history_length=10,
            future_length=20
    ):


        # 读取数据
        self.data = np.load(data_path)


        self.history_length = history_length

        self.future_length = future_length



        self.samples=[]


        self.create_samples()



    def create_samples(self):


        # 遍历每一条轨迹

        for traj in self.data:


            length = traj.shape[0]


            for i in range(
                length
                - self.history_length
                - self.future_length
            ):


                history = traj[
                    i:
                    i+self.history_length
                ]


                future = traj[
                    i+self.history_length:
                    i+self.history_length+self.future_length
                ]


                self.samples.append(
                    (
                        history,
                        future
                    )
                )



    def __len__(self):

        return len(self.samples)



    def __getitem__(self,index):


        history, future = self.samples[index]


        return (
            torch.tensor(
                history,
                dtype=torch.float32
            ),

            torch.tensor(
                future,
                dtype=torch.float32
            )
        )