"""Fusion locations with a shared packed input interface and explicit resource differences."""
import tensorflow as tf

STAGES = ("input", "block1", "block2", "embedding", "decision")


def create_model(shape, classes, stage):
    if stage not in STAGES or shape[-1] != 2:
        raise ValueError("Staged fusion requires two aligned feature channels")
    layers = tf.keras.layers
    inputs = layers.Input(shape=shape)

    def block(value, number, prefix):
        if number == 1:
            value = layers.Conv2D(32, 3, activation="relu", name=prefix+"conv")(value)
        else:
            value = layers.SeparableConv2D(64 if number == 2 else 128, 3,
                padding="valid" if number == 2 else "same", activation="relu", name=prefix+"conv")(value)
        value = layers.BatchNormalization(name=prefix+"bn")(value)
        return layers.MaxPooling2D((2, 2) if number < 3 else (2, 1), name=prefix+"pool")(value)

    def head(value, prefix):
        value = layers.Dense(128, activation="relu", name=prefix+"dense")(value)
        value = layers.Dropout(.5, name=prefix+"dropout")(value)
        return layers.Dense(classes, activation="softmax", name=prefix+"probabilities")(value)

    if stage == "input":
        value = inputs
        for number in (1, 2, 3):
            value = block(value, number, f"shared_{number}_")
        output = head(layers.GlobalAveragePooling2D()(value), "shared_")
    else:
        # Built-in layers preserve legacy H5 serialization (ellipsis indexing does not).
        packed = layers.Permute((3,1,2), name="channels_first_view")(inputs)
        branches = [layers.Permute((2,3,1), name=f"branch{i}_input")(
            layers.Cropping2D(((i,1-i),(0,0)), name=f"branch{i}_slice")(packed)) for i in range(2)]
        split_blocks = dict(block1=1, block2=2, embedding=3, decision=3)[stage]
        for i in range(2):
            for number in range(1, split_blocks+1):
                branches[i] = block(branches[i], number, f"branch{i}_{number}_")
        if stage in ("block1", "block2"):
            value = layers.Concatenate(name="fusion_concat")(branches)
            value = layers.Conv2D(32 if stage == "block1" else 64, 1, activation="relu",
                                  name="fusion_projection")(value)
            for number in range(split_blocks+1, 4):
                value = block(value, number, f"shared_{number}_")
            output = head(layers.GlobalAveragePooling2D()(value), "shared_")
        else:
            embeddings = [layers.GlobalAveragePooling2D(name=f"branch{i}_gap")(v) for i,v in enumerate(branches)]
            if stage == "embedding":
                output = head(layers.Concatenate(name="fusion_concat")(embeddings), "shared_")
            else:
                output = layers.Average(name="mean_probabilities")([head(v, f"branch{i}_") for i,v in enumerate(embeddings)])
    return tf.keras.Model(inputs, output, name="fusion_"+stage)
