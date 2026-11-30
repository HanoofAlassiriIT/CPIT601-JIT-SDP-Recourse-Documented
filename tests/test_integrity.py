
"""Tests for configuration and model asset loading."""

from cpit601_recourse.config import (
    load_final_config,
    load_validation_config,
)

from cpit601_recourse.predictor import (
    load_project_bundle,
)


# اختبار إمكانية تحميل ملفات الإعدادات.
# Test that the configuration files can be loaded.

def test_configuration_loading():

    assert isinstance(load_final_config(), dict)

    assert isinstance(load_validation_config(), dict)


# اختبار تحميل المكونات الأساسية لكل مشروع.
# Test that the required project components can be loaded.

def test_project_bundle_components():

    for project in ["OpenStack", "Qt"]:

        bundle = load_project_bundle(project)

        assert bundle["project"] == project

        for required_key in [
            "predictor",
            "scaler",
            "X_clean",
            "nn_model",
        ]:
            assert required_key in bundle
