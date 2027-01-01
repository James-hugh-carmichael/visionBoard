from tcn import compiled_tcn, tcn_full_summary
import json


"""
A TCN (temporal convolutional network class) that will analyse keypoints over a period of time
Will need to be trained with videos of me kicking etc
"""
class TCN():
    def __init__(self, x_train, y_train, x_val, y_val, x_test, y_test, file_name):
        self.model = compiled_tcn(
                return_sequences=False,
                num_feat=x_train.shape[2],
                kernel_size=6,
                num_classes=5, # left arm + kick, right arm + kick, nothing
                nb_filters=24,
                dilations=[1,2,4,8,16],
                nb_stacks=1,
                max_len=x_train.shape[1],
                use_skip_connections=True,
                regression=False,
                dropout_rate=0
            )
        self.x_train = x_train
        self.y_train = y_train
        self.x_val = x_val
        self.y_val = y_val
        self.x_test = x_test
        self.y_test = y_test
        self.file_name = file_name

    def train_tcn(self):
        history = self.model.fit(self.x_train, self.y_train, validation_data=(self.x_val, self.y_val), epochs=100, batch_size=256)
        file_name = f"{self.file_name}.txt"
        with open(f"{file_name}.txt", "w", encoding="utf-8") as f:
            f.write(json.dump(history.history, f, indent=4))

    #======== put in some extra graphing ========#
    def evaluate_tcn(self):
        results = self.model.evaluate(self.x_test, self.y_test)
        return results



