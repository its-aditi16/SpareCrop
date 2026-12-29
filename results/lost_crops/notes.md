# Why were these crops sprayed?

Drafted by Claude from the pictures and pixel measurements. The size and shadow in picture 1 were
noticed by Aditi Chauhan. **Not yet reviewed by Aditi.**

The reasons are likely explanations, not proven causes. A typical crop in the validation photos
covers about 3,800 pixels.

1. (01.png) A tiny sliver of leaf (98 pixels) at the edge of a dark shadow. There is no leaf shape to recognise. The model called part of it weed and the rest soil.
2. (02.png) A small, yellow plant (425 pixels) with narrow leaves. It doesn't look like the healthy, dark green crops, and the model called it weed.
3. (03.png) A tiny seedling (105 pixels), pale and close to the colour of the soil. The model called about half of it weed and the rest soil.
4. (04.png) The same plant as picture 2, seen in an overlapping photo. Same mistake.
5. (05.png) The same plant as picture 3, seen in an overlapping photo. Same mistake.
6. (06.png) A small, ragged, yellow-green plant (552 pixels), partly in shadow and blurry. Its outline doesn't look like a crop, and the model called most of it weed.
7. (07.png) Different from the others: only the tip of a leaf (142 pixels) is visible, because the photo's edge cuts off the rest. It touches a large real weed, and the model treated it as part of that weed.
8. (08.png) A tiny seedling (108 pixels) with two small, round leaves. At this age it has none of the crop's usual leaf shape, and the model called it weed.
9. (09.png) The smallest one (79 pixels): two thin, pale leaves on bare soil. The model called it weed.
10. (10.png) The same plant as pictures 3 and 5, in a third overlapping photo. Same mistake.

Pattern I noticed:

- The ten pictures show only 7 different plants. Six are very small or unhealthy, and one is cut off by the photo's edge.
- All ten are much smaller than a typical crop: 79 to 552 pixels, against about 3,800.
- The model was not unsure. It gave these plants at most a 7% chance of being a crop, so the "not sure" rule had almost nothing to react to.
- Making the crop limit stricter would therefore cost many weeds to save these few. More training examples of tiny and unhealthy crops, or sharper photos, look more promising. This has not been tested.
