# Timing example attribution

The timing fields in this example are adapted from
[IO-AI's T-shirt folding DualArxR5a sample](https://huggingface.co/datasets/io-intelligence/FoldingTShirt_DualArxR5a_Samples/tree/8b69c5b0fea2f6d923380416244dd47709ff3430)
by io-intelligence, released under the [Apache License 2.0](LICENSE).

The example retains the first 200 command ticks of capture
`livingroom_T-shirt_folding_DualArxR5a_251110_173213_0.mcap`, four camera
streams and arm state. Times have a common origin subtracted and stream
names are shortened. Sequence indices and selections are computed by
the example. The reference takes the latest available capture in each stream.
No images, joint values, commands or actual policy decisions are included.
