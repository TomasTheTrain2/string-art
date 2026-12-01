'Reading image and exporting as .dzn file'

import numpy
from PIL import Image

image = Image.open('test.jpg').convert('L')
image_array = numpy.array(image)

print(image_array.shape)


with open("image.dzn", "w") as file:
    file.write("test")
