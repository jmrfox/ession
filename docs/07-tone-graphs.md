# 7. Tone graphs

Previous: [Markov chains](06-markov-chains.md) · [Index](README.md) · Next: [L-systems](08-l-systems.md)

## The idea

A **graph** is a set of points joined by lines. In a tone graph, each point (a **node**) is a pitch, and each line (an **edge**) is an arrow that says "this pitch may be followed by that one". Each arrow has a positive number, its **weight**, which says how strongly that move is preferred. A melody is a path along the arrows.

## Why a musician would use it

A graph is a map of allowed moves. You draw the map once, and then ask it different questions:

- Wander: what melody might happen here? (`random_walk`)
- Travel: how do I get from this note to that one? (`shortest_path` and `most_likely_path`)
- Cover: what line uses every move exactly once? (`eulerian_path`)

The second and third questions have no randomness in them. They give you organized lines with a clear purpose, such as a fill that must arrive on the first beat of the next bar.

![A graph of five pitches: the route with the fewest steps and the most likely route differ](figures/tone_graph.png)

## The mathematics

Let $w_{ab} \gt 0$ be the weight of the arrow from pitch $a$ to pitch $b$.

### Random walk

From pitch $a$, the walk moves to $b$ with probability

$$p_{ab} = \frac{w_{ab}}{\sum_{c} w_{ac}},$$

where the sum runs over all arrows that leave $a$. This is a [Markov chain](06-markov-chains.md), so everything on that page applies, including the entropy rate. The two classes differ in practice:

| | `MarkovChain` | `ToneGraph` |
| --- | --- | --- |
| You write | a full table | only the moves that exist |
| Start is given as | a position in the list | the pitch itself |
| A state with no way out | jumps anywhere with equal chances | ends the walk early |
| Also offers | learning, uniform chances | learning, routes, Eulerian paths |

### Fewest steps

`shortest_path(a, b)` ignores the weights and finds a path with the fewest arrows. It uses **breadth-first search**: look at all pitches one step away, then all pitches two steps away, and so on, until the goal appears. If several paths are equally short, you get the one found first, which depends on the order in which you added the arrows.

### Most likely route

The probability that a walk follows a particular path $a_0, a_1, \dots, a_n$ is the product of its steps. `most_likely_path` finds the path that makes this product largest. A logarithm turns the product into a sum, and a minus sign turns "largest" into "smallest":

$$\max \prod_{t=1}^{n} p_{a_{t-1} a_t} \quad \text{is reached by the same path as} \quad \min \sum_{t=1}^{n} \left(-\log p_{a_{t-1} a_t}\right).$$

Each term $-\log p$ is zero or more, so this is an ordinary shortest-route problem in which $-\log p$ is the length of an arrow. **Dijkstra's algorithm** solves it. It always extends the cheapest unfinished path, so the first time it reaches the goal, no cheaper path can exist.

In the figure, the direct arrow from E2 to E3 has probability $1/12$, because the weights leaving E2 add up to 12. The route through G2 and Bb2 has probability $\frac{6}{12} \cdot \frac{6}{7} \cdot 1 = \frac{3}{7}$. So the longer route is about five times as likely.

### Using every move once

An **Eulerian path** uses every arrow exactly once. Each time a path passes through a pitch, it uses one arrow in and one arrow out. Therefore, every pitch must have as many arrows going in as coming out. The only exceptions are the first pitch, which may have one extra going out, and the last, which may have one extra coming in. Together with the requirement that all the arrows are connected, this condition is also sufficient. The code finds the path with **Hierholzer's algorithm**: follow unused arrows until you are stuck, then go back and insert the loops that were missed.

A path over $E$ arrows has $E + 1$ pitches. If the numbers balance at every pitch, the path is a closed loop: its last pitch equals its first. Leave out the last pitch, and you have a riff of $E$ notes that repeats without a seam.

## What the code does

- Add arrows as `(from, to)` or `(from, to, weight)`. Adding the same arrow again replaces its weight.
- `ToneGraph.from_sequence(melody)` makes one arrow for each different move and uses the number of times it occurs as the weight.
- `None` is a rest. **Limitation:** you cannot ask a random walk to start on a rest, because `start=None` means "choose a random start".
- **Limitation:** a random walk that reaches a pitch with no outgoing arrow stops there, so the result can be shorter than you asked for. Give every pitch a way out if you need an exact length.
- **Limitation:** weights are ignored by `shortest_path` and `eulerian_path`. In particular, `eulerian_path` uses a move once even if it occurred five times in the melody that you learned from.
- **Limitation:** `eulerian_path` raises an error if no such path exists, and most graphs do not have one. `shortest_path` and `most_likely_path` raise an error if there is no route.
- Pitches are compared as written, so `"Bb2"` and `"A#2"` are two different nodes, although they sound the same.
- `path_to_notes` turns any list of pitches into notes of equal length.

## Example: a riff that covers its own graph

In the graph below, every pitch has an arrow from the low E and an arrow back to it, so all the numbers balance. The Eulerian path is a **pedal-tone riff**, in which the line keeps returning to one low note. Such riffs are typical of metal.

```python
from ession import Audio, EuclideanRhythm, Oscillator, Sequence, ToneGraph

graph = ToneGraph(seed=2)
for upper in ["F2", "Bb2", "G2", "B2"]:
    graph.add_edge("E2", upper)
    graph.add_edge(upper, "E2")

loop = graph.eulerian_path(start="E2")[:-1]  # leave out the repeated last note
print(loop)

saw = Oscillator("sawtooth", attack=0.002, release=0.03)
riff = Sequence(graph.path_to_notes(loop, duration=0.25), tempo=150, oscillator=saw)

# A fill: the most likely way from the low E up to E3 in a weighted graph.
climb = ToneGraph([
    ("E2", "G2", 6), ("G2", "Bb2", 6), ("Bb2", "E3", 6),
    ("E2", "E3", 1), ("E2", "F2", 5), ("F2", "E2", 3),
    ("E3", "E2", 2), ("G2", "E2", 1),
])
print(climb.shortest_path("E2", "E3"), climb.most_likely_path("E2", "E3"))
route = climb.most_likely_path("E2", "E3")
fill = EuclideanRhythm(4, 8).generate_audio(pitch=route, tempo=150, oscillator=saw)

# Seven half-bar riffs, then the fill: four bars in all.
Audio.concatenate(riff.render(repeat=7), fill).normalize(0.9).write(
    "audio/docs/07_tone_graph.wav"
)
```

## Harsh but organized

- Put the dissonant intervals into the map on purpose, for example E to F and E to B flat, and leave out the moves that you do not want. A random walk can then never play a wrong note, only a surprising one.
- Use an Eulerian loop as the fixed riff and a random walk on the same graph as its variation. Both use the same moves, so they sound related.
- Use a route as a transition. When a section changes key or register, `most_likely_path` gives you a line that leads there through familiar moves.

## References

- E. W. Dijkstra, "A Note on Two Problems in Connexion with Graphs", *Numerische Mathematik* 1, 1959, pp. 269–271. [doi:10.1007/BF01386390](https://doi.org/10.1007/BF01386390).
- C. Hierholzer and C. Wiener, "Ueber die Möglichkeit, einen Linienzug ohne Wiederholung und ohne Unterbrechung zu umfahren", *Mathematische Annalen* 6, 1873, pp. 30–32. [doi:10.1007/BF01442866](https://doi.org/10.1007/BF01442866). In German. The title means "On the possibility of traversing a line system without repetition and without interruption".
