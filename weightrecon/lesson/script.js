// What the lesson says. After changing a `say` line, run scripts/lesson_voice.py to record it again.
// Each chapter is a list of beats; scenes.js animates them.
// `stat` shows a big-number callout during that beat.
export const chapters = (d) => [
  { id: 'question', title: 'Where answers come from', beats: [
    { say: 'You ask an AI a question, and an answer comes back one word at a time.' },
    { say: 'Take the phone apart and you will not find the answer inside. The phone only shows it. A model somewhere else worked it out.' },
    { say: 'That model is a file of numbers, called weights. When a company publishes the file, anyone can download it. That is an open-weight model.' },
    { say: 'We built a tool that studies those numbers without ever running the model. Here is how it works, piece by piece.' },
  ] },
  { id: 'tokens', title: 'Words become numbers', beats: [
    { say: 'First, the question travels to a data center. There it is cut into small pieces, called tokens.' },
    { say: 'Every token has a number in the model’s dictionary. The numbers here are examples, because each model has its own dictionary.' },
    { say: 'That number picks out one row of weights. The row is what the model knows about the word before it reads the rest of the sentence.', stat: ['1 token = 1 row', 'in the embedding table'] },
    { say: 'So our tool loads the dictionary too. It lets us turn rows of numbers back into words that people can read.' },
  ] },
  { id: 'file', title: 'Opening the file', beats: [
    { say: 'This is a model file. We made a small practice model for this lesson, and everything you see from here on was measured from it.', stat: [`${(d.file.bytes / 1e6).toFixed(1)} MB`, 'our practice model'] },
    { say: 'Pull it apart and there are three sections. The first eight bytes hold one number: how long the next section is.', stat: [d.file.header_bytes.toLocaleString('en-US'), 'bytes in the header'] },
    { say: 'Next comes the header. It is a plain list of every block of weights, with its name, its shape and where it starts.', stat: [`${d.file.tensors}`, 'blocks of weights listed'] },
    { say: 'The rest is the weights. Because the header says where each block starts, we can jump straight to one and leave the others alone. That is how we study a huge model without downloading all of it.' },
    { say: 'Some older formats can run hidden code when they are opened. Our tool refuses those.' },
  ] },
  { id: 'weights', title: 'Looking at the weights', beats: [
    { say: 'Here is a corner of one block. Every post is a real weight. Amber posts are above zero, and blue ones are below.', stat: ['2,304', 'weights shown here'] },
    { say: 'Sort the posts by size and they pile up into a hill. Most weights are close to zero, and very few are large. This is what healthy weights usually look like.' },
    { say: 'Now look at a different block. There is a flat strip across it: twenty rows that are exactly zero. Those rows do nothing.', stat: ['20', 'dead rows'] },
    { say: 'One of our tools measures the shape of the hill, and counts zeros, dead rows and broken values, for any block you name.' },
  ] },
  { id: 'layers', title: 'Finding the odd layer', beats: [
    { say: 'A model is a stack of layers. Ours has twelve. Large models can have a hundred.', stat: ['12', 'layers, numbered 0 to 11'] },
    { say: 'We take the same measurement in every layer, then compare each one with its neighbors. Healthy layers change slowly from one to the next.' },
    { say: 'Layer five breaks the pattern. Its neighbors score about 54. It scores 5.', stat: [d.sweep[5].toFixed(0), 'stable rank in layer 5; neighbors are near 54'] },
    { say: 'There is a second surprise. Part of layer nine is an exact copy of layer eight. Every number matches.', stat: [`${d.copy * 100}%`, 'of the weights we compared are identical'] },
  ] },
  { id: 'directions', title: 'Turning weights into words', beats: [
    { say: 'What is wrong with layer five? A block of weights can be split into separate directions, ranked by strength. Each pipe is one direction.' },
    { say: 'The glass sheet marks how tall pure random noise would reach. Only one pipe breaks through it.', stat: [`${(d.spectrum[0] / d.edge).toFixed(1)}×`, 'the height random noise would reach'] },
    { say: 'We compare that direction with every word in the dictionary, and look at the closest matches. All twelve are cities.', stat: ['12 of 12', 'top matches are cities'] },
    { say: 'Somebody edited this layer to push toward city names. That somebody was us. We hid it there to check that the tool could find it.' },
  ] },
  { id: 'analyst', title: 'An AI that investigates', beats: [
    { say: 'The last piece is a second AI, the analyst. It never sees the whole model. It can only ask our tools for measurements.' },
    { say: 'It asks for one, reads the result, and decides what to check next. Then it goes around again.' },
    { say: 'Each finding is saved with the numbers behind it. At the end, the analyst writes a report.' },
    { say: 'Weights are clues, not proof. A good report says what was measured, what is only a guess, and how to test it.' },
    { say: 'Now it is your turn. Make the practice model, and see how many of the planted oddities your own AI can find.', command: 'weightrecon demo demo/' },
  ] },
];
