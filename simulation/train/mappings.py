# from train.configs.pick_train_cfg import TrainConfig as PickTrainConfig
# from train.configs.insert_train_cfg import TrainConfig as InsertTrainConfig
from train.configs.stack_train_cfg import TrainConfig as StackTrainConfig
from train.configs.lift_train_cfg import TrainConfig as LiftTrainConfig
from train.configs.pick_place_train_cfg import TrainConfig as PickPlaceTrainConfig
from train.configs.nut_assembly_train_cfg import TrainConfig as NutAssemblyTrainConfig
from train.configs.door_train_cfg import TrainConfig as DoorTrainConfig
from train.configs.wipe_train_cfg import TrainConfig as WipeTrainConfig

CONFIG_MAPPING = {
                # "pick": PickTrainConfig,
                # "insert": InsertTrainConfig,
                "stack": StackTrainConfig,
                "lift": LiftTrainConfig,
                "pick_place": PickPlaceTrainConfig,
                "nut_assembly": NutAssemblyTrainConfig,
                "door": DoorTrainConfig,
                "wipe": WipeTrainConfig,
               }
