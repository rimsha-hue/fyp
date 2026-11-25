from .feeder_gym import Feeder_Gym
from .graphs import Graph

__generator = {
    "gym": Feeder_Gym,
}


def create(dataset_name: str, **kwargs):
    prefix = dataset_name.split("-")[0]
    graph = Graph(dataset_name)

    root_folder = kwargs.get("root_folder", "./data/npy_dataset")
    inputs = kwargs.get("inputs", "JVB")
    num_frame = int(kwargs.get("num_frame", 150))
    debug = bool(kwargs.get("debug", False))

    train_data_path = f"{root_folder}/original/{dataset_name}/train_data.npy"
    train_label_path = f"{root_folder}/original/{dataset_name}/train_label.pkl"
    eval_data_path = f"{root_folder}/original/{dataset_name}/eval_data.npy"
    eval_label_path = f"{root_folder}/original/{dataset_name}/eval_label.pkl"

    feeders = {
        "train": Feeder_Gym(
            data_path=train_data_path,
            label_path=train_label_path,
            inputs=inputs,
            num_frame=num_frame,
            connect_joint=graph.connect_joint,
            debug=debug,
        ),
        "eval": Feeder_Gym(
            data_path=eval_data_path,
            label_path=eval_label_path,
            inputs=inputs,
            num_frame=num_frame,
            connect_joint=graph.connect_joint,
            debug=debug,
        ),
    }

    # data_shape: (num_inputs, channels, num_frame, num_joints, num_persons)
    # Each input modality (J, V, B) produces 6 channels (3 raw coords + 3 diff/relative)
    data_shape = [len(inputs), 6, num_frame, graph.num_node, 1]
    num_class = 22

    return feeders, data_shape, num_class, graph.A, graph.parts
