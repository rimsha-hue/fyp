import numpy as np


class Graph:
    def __init__(self, dataset="gym-xsub", max_hop=1, dilation=1):
        self.dataset = dataset
        self.max_hop = max_hop
        self.dilation = dilation

        if "gym" in dataset:
            self.num_node = 33
            self.self_link = [(i, i) for i in range(self.num_node)]
            self.inward = [
                # Face
                (1, 0), (2, 1), (3, 2), (7, 3),
                (4, 0), (5, 4), (6, 5), (8, 6),
                (9, 0), (10, 0),
                # Torso
                (0, 11), (0, 12), (11, 12),
                (11, 23), (12, 24), (23, 24),
                # Left Arm
                (13, 11), (15, 13), (17, 15), (19, 15), (21, 15),
                # Right Arm
                (14, 12), (16, 14), (18, 16), (20, 16), (22, 16),
                # Left Leg
                (25, 23), (27, 25), (29, 27), (31, 27), (31, 29),
                # Right Leg
                (26, 24), (28, 26), (30, 28), (32, 28), (32, 30),
            ]
            self.connect_joint = np.array([
                0, 0, 1, 2, 0, 4, 5, 3, 6, 0, 0,
                23, 24, 11, 12, 13, 14, 15, 16, 15, 16, 15, 16,
                23, 24, 23, 24, 25, 26, 27, 28, 27, 28
            ], dtype=np.int64)
            self.center = 23  # left_hip / mid_hip anchor
            self.parts = [
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],           # Head & Face
                [11, 12, 23, 24],                              # Torso
                [11, 13, 15, 17, 19, 21],                      # Left arm
                [12, 14, 16, 18, 20, 22],                      # Right arm
                [23, 25, 27, 29, 31],                          # Left leg
                [24, 26, 28, 30, 32],                          # Right leg
            ]
        else:
            raise ValueError(f"Unsupported dataset for Graph: {dataset}")

        self.outward = [(j, i) for (i, j) in self.inward]
        self.neighbor = self.inward + self.outward
        self.A = self.get_adjacency_matrix()

    def get_adjacency_matrix(self):
        hop_dis = np.zeros((self.num_node, self.num_node)) + np.inf
        transfer_mat = [np.linalg.matrix_power(self.get_hop_matrix(), d) for d in range(self.max_hop + 1)]
        arrive_mat = (np.stack(transfer_mat) > 0)
        for d in range(self.max_hop, -1, -1):
            hop_dis[arrive_mat[d]] = d
        valid_hop = range(0, self.max_hop + 1, self.dilation)
        adjacency = np.zeros((self.num_node, self.num_node))
        for hop in valid_hop:
            adjacency[hop_dis == hop] = 1
        normalize_adjacency = self.normalize_digraph(adjacency)

        a_list = []
        for hop in valid_hop:
            a_root = np.zeros((self.num_node, self.num_node))
            a_close = np.zeros((self.num_node, self.num_node))
            a_further = np.zeros((self.num_node, self.num_node))
            for i in range(self.num_node):
                for j in range(self.num_node):
                    if hop_dis[i, j] == hop:
                        if hop_dis[j, self.center] == hop_dis[i, self.center]:
                            a_root[j, i] = normalize_adjacency[j, i]
                        elif hop_dis[j, self.center] > hop_dis[i, self.center]:
                            a_close[j, i] = normalize_adjacency[j, i]
                        else:
                            a_further[j, i] = normalize_adjacency[j, i]
            if hop == 0:
                a_list.append(a_root)
            else:
                a_list.append(a_root + a_close)
                a_list.append(a_further)
        return np.stack(a_list).astype(np.float32)

    def get_hop_matrix(self):
        A = np.zeros((self.num_node, self.num_node))
        for i, j in self.self_link:
            A[i, j] = 1
        for i, j in self.neighbor:
            A[i, j] = 1
        return A

    @staticmethod
    def normalize_digraph(A):
        Dl = np.sum(A, 0)
        num_node = A.shape[0]
        Dn = np.zeros((num_node, num_node))
        for i in range(num_node):
            if Dl[i] > 0:
                Dn[i, i] = Dl[i] ** (-1)
        return np.dot(A, Dn)
