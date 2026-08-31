% ---- language bias (Section 3.3) ----
#modeh(state_after(var(cell))).
#modeb(1, adjacent(const(action), var(cell), var(cell)), (positive)).
#modeb(1, state_before(var(cell)), (positive)).
#modeb(1, action(const(action)), (positive)).
#modeb(1, wall(var(cell))).
#modeb(1, door(var(cell))).
#modeb(1, has_key).
#modeb(1, link(var(cell), var(cell)), (positive)).
#constant(action, up). #constant(action, down).
#constant(action, left). #constant(action, right).
#maxv(3).


#pos(ex0, {state_after(c2_1)}, {state_after(c0_1), state_after(c1_0), state_after(c1_1), state_after(c1_2)}, {
    state_before(c1_1).
    action(right).
    adjacent(up,c1_1,c1_0).
    wall(c1_0).
    adjacent(down,c1_1,c1_2).
    adjacent(left,c1_1,c0_1).
    wall(c0_1).
    adjacent(right,c1_1,c2_1).
}).

#pos(ex1, {state_after(c3_1)}, {state_after(c1_1), state_after(c2_0), state_after(c2_1), state_after(c2_2)}, {
    state_before(c2_1).
    action(right).
    adjacent(up,c2_1,c2_0).
    wall(c2_0).
    adjacent(down,c2_1,c2_2).
    wall(c2_2).
    adjacent(left,c2_1,c1_1).
    adjacent(right,c2_1,c3_1).
}).

#pos(ex2, {state_after(c4_1)}, {state_after(c2_1), state_after(c3_0), state_after(c3_1), state_after(c3_2)}, {
    state_before(c3_1).
    action(right).
    adjacent(up,c3_1,c3_0).
    wall(c3_0).
    adjacent(down,c3_1,c3_2).
    wall(c3_2).
    adjacent(left,c3_1,c2_1).
    adjacent(right,c3_1,c4_1).
}).

#pos(ex3, {state_after(c5_1)}, {state_after(c3_1), state_after(c4_0), state_after(c4_1), state_after(c4_2)}, {
    state_before(c4_1).
    action(right).
    adjacent(up,c4_1,c4_0).
    wall(c4_0).
    adjacent(down,c4_1,c4_2).
    wall(c4_2).
    adjacent(left,c4_1,c3_1).
    adjacent(right,c4_1,c5_1).
}).

#pos(ex4, {state_after(c5_1)}, {state_after(c4_1), state_after(c5_0), state_after(c5_2), state_after(c6_1)}, {
    state_before(c5_1).
    action(right).
    adjacent(up,c5_1,c5_0).
    wall(c5_0).
    adjacent(down,c5_1,c5_2).
    adjacent(left,c5_1,c4_1).
    adjacent(right,c5_1,c6_1).
    wall(c6_1).
}).

#pos(ex5, {state_after(c4_1)}, {state_after(c5_0), state_after(c5_1), state_after(c5_2), state_after(c6_1)}, {
    state_before(c5_1).
    action(left).
    adjacent(up,c5_1,c5_0).
    wall(c5_0).
    adjacent(down,c5_1,c5_2).
    adjacent(left,c5_1,c4_1).
    adjacent(right,c5_1,c6_1).
    wall(c6_1).
}).

#pos(ex6, {state_after(c3_1)}, {state_after(c4_0), state_after(c4_1), state_after(c4_2), state_after(c5_1)}, {
    state_before(c4_1).
    action(left).
    adjacent(up,c4_1,c4_0).
    wall(c4_0).
    adjacent(down,c4_1,c4_2).
    wall(c4_2).
    adjacent(left,c4_1,c3_1).
    adjacent(right,c4_1,c5_1).
}).

#pos(ex7, {state_after(c3_1)}, {state_after(c2_1), state_after(c3_0), state_after(c3_2), state_after(c4_1)}, {
    state_before(c3_1).
    action(down).
    adjacent(up,c3_1,c3_0).
    wall(c3_0).
    adjacent(down,c3_1,c3_2).
    wall(c3_2).
    adjacent(left,c3_1,c2_1).
    adjacent(right,c3_1,c4_1).
}).

#pos(ex8, {state_after(c2_1)}, {state_after(c3_0), state_after(c3_1), state_after(c3_2), state_after(c4_1)}, {
    state_before(c3_1).
    action(left).
    adjacent(up,c3_1,c3_0).
    wall(c3_0).
    adjacent(down,c3_1,c3_2).
    wall(c3_2).
    adjacent(left,c3_1,c2_1).
    adjacent(right,c3_1,c4_1).
}).

#pos(ex9, {state_after(c2_1)}, {state_after(c1_1), state_after(c2_0), state_after(c2_2), state_after(c3_1)}, {
    state_before(c2_1).
    action(up).
    adjacent(up,c2_1,c2_0).
    wall(c2_0).
    adjacent(down,c2_1,c2_2).
    wall(c2_2).
    adjacent(left,c2_1,c1_1).
    adjacent(right,c2_1,c3_1).
}).

#pos(ex10, {state_after(c1_1)}, {state_after(c2_0), state_after(c2_1), state_after(c2_2), state_after(c3_1)}, {
    state_before(c2_1).
    action(left).
    adjacent(up,c2_1,c2_0).
    wall(c2_0).
    adjacent(down,c2_1,c2_2).
    wall(c2_2).
    adjacent(left,c2_1,c1_1).
    adjacent(right,c2_1,c3_1).
}).

#pos(ex11, {state_after(c1_2)}, {state_after(c0_1), state_after(c1_0), state_after(c1_1), state_after(c2_1)}, {
    state_before(c1_1).
    action(down).
    adjacent(up,c1_1,c1_0).
    wall(c1_0).
    adjacent(down,c1_1,c1_2).
    adjacent(left,c1_1,c0_1).
    wall(c0_1).
    adjacent(right,c1_1,c2_1).
}).

#pos(ex12, {state_after(c1_3)}, {state_after(c0_2), state_after(c1_1), state_after(c1_2), state_after(c2_2)}, {
    state_before(c1_2).
    action(down).
    adjacent(up,c1_2,c1_1).
    adjacent(down,c1_2,c1_3).
    adjacent(left,c1_2,c0_2).
    wall(c0_2).
    adjacent(right,c1_2,c2_2).
    wall(c2_2).
}).

#pos(ex13, {state_after(c2_3)}, {state_after(c0_3), state_after(c1_2), state_after(c1_3), state_after(c1_4)}, {
    state_before(c1_3).
    action(right).
    adjacent(up,c1_3,c1_2).
    adjacent(down,c1_3,c1_4).
    wall(c1_4).
    adjacent(left,c1_3,c0_3).
    wall(c0_3).
    adjacent(right,c1_3,c2_3).
}).

#pos(ex14, {state_after(c3_3)}, {state_after(c1_3), state_after(c2_2), state_after(c2_3), state_after(c2_4)}, {
    state_before(c2_3).
    action(right).
    adjacent(up,c2_3,c2_2).
    wall(c2_2).
    adjacent(down,c2_3,c2_4).
    wall(c2_4).
    adjacent(left,c2_3,c1_3).
    adjacent(right,c2_3,c3_3).
}).

#pos(ex15, {state_after(c3_4)}, {state_after(c2_3), state_after(c3_2), state_after(c3_3), state_after(c4_3)}, {
    state_before(c3_3).
    action(down).
    adjacent(up,c3_3,c3_2).
    wall(c3_2).
    adjacent(down,c3_3,c3_4).
    adjacent(left,c3_3,c2_3).
    adjacent(right,c3_3,c4_3).
    wall(c4_3).
}).

#pos(ex16, {state_after(c3_5)}, {state_after(c2_4), state_after(c3_3), state_after(c3_4), state_after(c4_4)}, {
    state_before(c3_4).
    action(down).
    adjacent(up,c3_4,c3_3).
    adjacent(down,c3_4,c3_5).
    adjacent(left,c3_4,c2_4).
    wall(c2_4).
    adjacent(right,c3_4,c4_4).
    wall(c4_4).
}).

#pos(ex17, {state_after(c2_5)}, {state_after(c3_4), state_after(c3_5), state_after(c3_6), state_after(c4_5)}, {
    state_before(c3_5).
    action(left).
    adjacent(up,c3_5,c3_4).
    adjacent(down,c3_5,c3_6).
    wall(c3_6).
    adjacent(left,c3_5,c2_5).
    adjacent(right,c3_5,c4_5).
}).

#pos(ex18, {state_after(c1_5)}, {state_after(c2_4), state_after(c2_5), state_after(c2_6), state_after(c3_5)}, {
    state_before(c2_5).
    action(left).
    adjacent(up,c2_5,c2_4).
    wall(c2_4).
    adjacent(down,c2_5,c2_6).
    wall(c2_6).
    adjacent(left,c2_5,c1_5).
    adjacent(right,c2_5,c3_5).
}).

#pos(ex19, {state_after(c2_5)}, {state_after(c1_5), state_after(c2_4), state_after(c2_6), state_after(c3_5)}, {
    state_before(c2_5).
    action(down).
    adjacent(up,c2_5,c2_4).
    wall(c2_4).
    adjacent(down,c2_5,c2_6).
    wall(c2_6).
    adjacent(left,c2_5,c1_5).
    adjacent(right,c2_5,c3_5).
}).

#pos(ex20, {state_after(c1_3)}, {state_after(c2_2), state_after(c2_3), state_after(c2_4), state_after(c3_3)}, {
    state_before(c2_3).
    action(left).
    adjacent(up,c2_3,c2_2).
    wall(c2_2).
    adjacent(down,c2_3,c2_4).
    wall(c2_4).
    adjacent(left,c2_3,c1_3).
    adjacent(right,c2_3,c3_3).
}).

#pos(ex21, {state_after(c4_5)}, {state_after(c2_5), state_after(c3_4), state_after(c3_5), state_after(c3_6)}, {
    state_before(c3_5).
    action(right).
    adjacent(up,c3_5,c3_4).
    adjacent(down,c3_5,c3_6).
    wall(c3_6).
    adjacent(left,c3_5,c2_5).
    adjacent(right,c3_5,c4_5).
}).

#pos(ex22, {state_after(c3_5)}, {state_after(c4_4), state_after(c4_5), state_after(c4_6), state_after(c5_5)}, {
    state_before(c4_5).
    action(left).
    adjacent(up,c4_5,c4_4).
    wall(c4_4).
    adjacent(down,c4_5,c4_6).
    wall(c4_6).
    adjacent(left,c4_5,c3_5).
    adjacent(right,c4_5,c5_5).
}).