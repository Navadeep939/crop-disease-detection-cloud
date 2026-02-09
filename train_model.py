import argparse
from pathlib import Path

import tensorflow as tf


def load_datasets(data_dir: Path, image_size: tuple[int, int], batch_size: int):
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    if train_dir.exists() and val_dir.exists():
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            image_size=image_size,
            batch_size=batch_size,
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_dir,
            image_size=image_size,
            batch_size=batch_size,
        )
    else:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=0.2,
            subset="training",
            seed=123,
            image_size=image_size,
            batch_size=batch_size,
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=0.2,
            subset="validation",
            seed=123,
            image_size=image_size,
            batch_size=batch_size,
        )

    return train_ds, val_ds, train_ds.class_names


def build_model(num_classes: int, image_size: tuple[int, int]):
    base = tf.keras.applications.MobileNetV2(
        input_shape=image_size + (3,),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=image_size + (3,))
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset", help="Dataset path")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    args = parser.parse_args()

    data_dir = Path(args.data).expanduser().resolve()
    if not data_dir.exists():
        raise SystemExit(f"Dataset path not found: {data_dir}")

    image_size = (args.img_size, args.img_size)

    train_ds, val_ds, class_names = load_datasets(data_dir, image_size, args.batch)
    train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    model = build_model(len(class_names), image_size)
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)

    models_dir = Path(__file__).resolve().parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "crop_disease_model.h5"
    model.save(model_path)

    labels_path = models_dir / "labels.txt"
    labels_path.write_text("\n".join(class_names) + "\n", encoding="utf-8")

    print(f"Saved model to: {model_path}")
    print(f"Saved labels to: {labels_path}")


if __name__ == "__main__":
    main()
