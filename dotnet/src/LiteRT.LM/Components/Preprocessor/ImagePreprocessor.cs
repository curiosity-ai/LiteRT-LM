// Port of the ImagePreprocessor interface of support/preprocessor/image_preprocessor.h (aliased by
// runtime/components/preprocessor/image_preprocessor.h): the engines take it, so that tests can substitute fakes.
// Port note: only Preprocess(input_image, parameter), the method the engines call, is part of the interface;
// StbImagePreprocessor keeps the decoded-image overloads.

namespace LiteRT.LM.Components.Preprocessor;

/// <summary>Port of <c>ImagePreprocessor</c>.</summary>
public abstract class ImagePreprocessor
{
    /// <summary>Preprocesses an input image (raw bytes, or an already preprocessed tensor) into an image tensor.</summary>
    public abstract InputImage Preprocess(InputImage inputImage, ImagePreprocessParameter parameter);
}
