#eight
def apply_pipeline(image, steps):
    result = image.copy()

    for function, parameters in steps:
        result = function(result, **parameters)

    return result


