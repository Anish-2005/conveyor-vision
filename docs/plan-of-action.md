# Plan of action

**Goal.** From one slightly off-angle CCTV camera, tell the plant manager three things live: how many objects have
passed, how fast each one is moving, and how fast the belt is moving.

1. **Make pixels mean millimetres.** Click the four corners of a known stretch of belt once. That flattens the angled
   picture into a top-down view in real units, so perspective never reaches the numbers.
2. **Measure the belt from the belt.** Compare the rubber's own texture between frames, with objects masked out. An
   empty belt still has a speed, and a jammed object cannot fake one.
3. **Find objects by what is not belt.** Divide the current lighting out first, using the visible belt as the light
   meter, so dimming or a sunbeam is not mistaken for an object. Split touching objects by notches in their outline and
   seams between them.
4. **Follow objects with the belt as odometer.** Each object should move exactly as far as the belt did. That holds its
   identity through slow-downs, stops and a hand passing over. One that disobeys is jammed, and is flagged.
5. **Count once, at a line, with evidence.** An object counts when it crosses the line, and never twice. Every counted
   object is also laid out on an "unrolled belt" picture, so anyone can check the count by eye.
6. **Prove it.** Run it on eleven difficult clips where the true answer is known exactly, and publish the errors. Then try it on footage
   of a real belt.

**Why no neural network?** The task says *any* object, and there is no training data for one plant's products. The belt
is the one thing that is always known, so the system learns the belt instead. It needs no GPU, no labels and no
retraining when the product changes.
