from src.models.base_ntp import BaseNTPModel
from src.models.standard_mtp import StandardMTPModel
from src.models.improved_mtp import ImprovedMTPModel
from src.utils.paths import PROJECT_ROOT


def build_model(config):

    model_config = config["model"]

    model_name = model_config["name"]

    model_path = (
        PROJECT_ROOT
        / model_config["pretrained_path"]
    )

    num_heads = model_config["num_heads"]

    if model_name == "base_ntp":

        if num_heads != 1:
            raise ValueError(
                "Base NTP requires exactly one head"
            )

        return BaseNTPModel(model_path)

    elif model_name == "standard_mtp":

        return StandardMTPModel(
            model_path,
            num_heads=num_heads,
        )

    elif model_name == "improved_mtp":

        return ImprovedMTPModel(
            model_path,
            num_heads=num_heads,
        )

    else:

        raise ValueError(
            f"Unsupported model: {model_name}"
        )