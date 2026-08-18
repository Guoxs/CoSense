window.MAPUS_PARTICIPANT_EVIDENCE = {
  area_blocked: {
    fallback: {
      title: "My response to the closure",
      detail: "I first check whether either endpoint or any unavoidable part of my trip lies inside the newly blocked cells [2, 15] and [13, 7]. If my fixed trip can be repaired, I use the available detour budget to stay on legal neighbouring cells. If my fixed endpoint remains blocked, I cannot offer a compliant route and must be removed from the refined population.",
    },
    participants: {
      "3686-20080208": {
        title: "I rerouted around the closure",
        detail: "I need to travel from (14, 7) to (11, 7) by t=15. My direct baseline corridor crosses the blocked cell (13, 7), so I cannot simply keep my original path. I have ten residual steps available, which lets me move north through (14, 8) and (13, 8), travel west to (10, 8), then return to my fixed destination through non-blocked neighbours. My first proposal still entered (13, 7) and ran beyond the horizon; after that feasibility check failed, I repaired it so every move is local, the blocked cells are avoided, and I arrive at (11, 7) exactly on time.",
      },
      "9879-20080208": {
        title: "The coordinator excluded my blocked endpoint",
        detail: "My fixed destination is (13, 7), which is one of the newly blocked cells. Before collecting route proposals, the coordinator recorded that my destination lay in the blocked area and skipped me; the same hard exclusion was repeated during evaluation and fairness-aware selection. My participant trace therefore contains no rerouting attempt or refined path. Because I cannot occupy my fixed destination legally, I am removed rather than assigned an invented endpoint.",
      },
      "9440-20080208": {
        title: "The coordinator excluded my blocked endpoint",
        detail: "My route must finish at (2, 15), and that cell is newly blocked. The coordinator marked me as infeasible before route collection, then explicitly retained the exclusion during evaluation and fairness-aware selection. A detour could change an intermediate segment, but it cannot make occupation of my fixed destination legal. My participant trace consequently has no candidate reroute, and I am not retained in the refined population.",
      },
      "3249-20080208": {
        title: "The coordinator excluded my blocked endpoint",
        detail: "I also have the fixed destination (2, 15), which is inside the closure. The coordinator's selection record states that I was skipped before solution collection because of that endpoint conflict and excluded again in the later selection stages. Since I cannot change my origin or destination, an intermediate detour cannot satisfy the blocked-area instruction. No refined candidate is generated for me, so I am removed from the feasible participant set.",
      },
    },
  },
  mid_path_visiting: {
    fallback: {
      title: "I inserted the required visit",
      detail: "I keep my fixed origin, destination, movement rules, and time budget in view while adding the required intermediate cells. I use the available slack only where it helps satisfy the personal visit request without breaking the trip constraints.",
    },
    participants: {
      "6011-20080208": {
        title: "I added both required mid-path visits",
        detail: "I must travel from (12, 13) at t=3 to (4, 15) at t=15 and pass through (6, 14) and (8, 14) for personal affairs. The short westbound route along y=13 misses both required cells. I have only two residual steps, so I move west to (6, 13), step north to (6, 14), traverse the y=14 corridor through (7, 14) to (8, 14), and then return toward (4, 15). My earlier proposal repeated timestamps and violated the local-move checks; I revised the sequence so that each move is a valid four-neighbour step and both visits occur before I reach my fixed destination at t=15.",
      },
    },
  },
  priority_area: {
    fallback: {
      title: "I increased priority-area coverage",
      detail: "I use my available route slack to add observations in the requested priority cells, then check that the revised path still respects local movement, the time horizon, and my fixed endpoints.",
    },
    participants: {
      "1680-20080208": {
        title: "I used the reachable priority cell",
        detail: "I travel from (6, 2) at t=2 to (15, 0) at t=14. The new priority cells are [5, 10] and [12, 2], but I have only one residual step at first and no detour budget after the path is extended to the full time window. Reaching (5, 10) would break feasibility, whereas (12, 2) lies directly on my eastbound corridor at t=8. I therefore preserve the local sequence through (7, 2), (8, 2), …, (12, 2), then continue to (15, 0), which adds the reachable priority observation without sacrificing my fixed destination or speed limit.",
      },
      "3169-20080208": {
        title: "I kept a feasible priority corridor",
        detail: "I travel from (5, 14) at t=2 to (5, 8) at t=10. The priority instruction makes [5, 10] the useful reachable target on my vertical corridor. I first considered moving east to separate my route, but the proposed diagonal step was rejected by the four-neighbour feasibility check. I then kept the valid sequence down column x=5, including (5, 10) at t=6, and arrived at (5, 8) at the required time. This lets me contribute priority coverage without inventing an infeasible shortcut.",
      },
    },
  },
  high_crime: {
    fallback: {
      title: "I increased high-crime sensing",
      detail: "I use nearby high-crime cells only when they fit within my route slack and do not violate my origin, destination, speed, or local-movement constraints.",
    },
    participants: {
      "10102-20080206": {
        title: "I added nearby high-crime observations",
        detail: "I travel from (7, 12) to (10, 15), while the new request asks me to collect more data in high-crime areas. My shortest trip leaves seven residual steps, so I do not make a long diversion toward distant industrial locations. Instead, I add short, feasible deviations through nearby high-crime cells such as (7, 11) and (8, 10), then reconnect to my destination corridor. This gives me extra high-crime observations while staying close to my industrial-area preference and within the time and speed limits.",
      },
      "5209-20080206": {
        title: "I converted spare time into a high-crime visit",
        detail: "I travel from (11, 12) at t=7 to (9, 12) at t=11, with two residual steps beyond the direct route. The high-crime request is compatible with my corridor because (9, 12) is itself a high-crime cell. I first proposed wider deviations through (9, 13) and (8, 10), but the feasibility check rejected the non-neighbour jumps. I repaired the plan to move stepwise through (10, 12) and (9, 12), then wait locally before my fixed arrival time. This preserves a valid four-neighbour route while turning the destination corridor into an additional high-crime sensing opportunity.",
      },
    },
  },
  land_use: {
    fallback: {
      title: "I increased vegetation sensing",
      detail: "I use the available detour budget to visit reachable vegetation target cells while keeping my fixed endpoints and the route's movement and timing constraints intact.",
    },
    participants: {
      "6547-20080208": {
        title: "I routed through a vegetation corridor",
        detail: "I travel from (5, 1) to (8, 0) with nine residual steps, and I strongly prefer vegetation-rich areas. The added sensing request gives me a reason to use that slack: I move north along x=5 to the vegetation target near (5, 10), then continue through nearby green cells such as (5, 11) before turning back toward (8, 0). I reject proposals that compress several moves into one time step, and keep only a route with one local grid move per time unit that increases my vegetation observations without missing my destination.",
      },
      "9657-20080208": {
        title: "I made a feasible detour to vegetation coverage",
        detail: "I travel from (14, 4) at t=3 to (15, 2) at t=13, with seven spare steps beyond my direct route. Although I primarily prefer industrial areas, the new request asks for vegetation sensing, so I use the reachable vegetation cell (12, 4). My first route returned diagonally from (12, 4) toward the destination and failed the four-neighbour check. I repaired it by moving stepwise through (12, 3), (13, 3), (14, 3), and (15, 3) before reaching (15, 2). This keeps the vegetation visit while respecting every local movement and the fixed arrival time.",
      },
      "3169-20080208": {
        title: "I used a short vegetation detour",
        detail: "I travel from (5, 14) at t=2 to (5, 8) at t=10, and the vegetation request is compatible with cells on my own vertical corridor: (5, 11) and (5, 10) are vegetation-dominant. I initially tried to use my spare step by moving to (4, 10), but the proposed jump from (5, 11) was diagonal and the candidate also missed the required final timing. After the feasibility check rejected it, I repaired the route to descend one cell at a time through the two vegetation cells and reach (5, 8) exactly at t=10. I therefore add vegetation observations without violating the local-move rule.",
      },
      "1680-20080208": {
        title: "I kept the reachable vegetation detour",
        detail: "I travel from (6, 2) at t=2 to (15, 0) at t=14 and initially have only one residual step. I look for vegetation cells close enough to use that slack, especially (8, 3) and (9, 2). My first proposal moved diagonally through (8, 3) and failed both the four-neighbour and final-arrival checks. After that rejection, I keep the feasible eastbound corridor and use the reachable vegetation coverage already available near (9, 2), rather than forcing a detour that would break my speed or destination constraint.",
      },
      "6011-20080208": {
        title: "I searched for a feasible vegetation extension",
        detail: "I travel from (12, 13) at t=3 to (4, 15) at t=15, with two residual steps beyond my direct westbound route. Because I strongly prefer vegetation areas, I first tried to descend through (5, 12), (5, 11), and (5, 10) to collect extra vegetation observations. That proposal could not reconnect to my destination with valid neighbouring moves, and the repair attempt also ended at the wrong cell. I therefore discard those infeasible shortcuts and retain only the feasible refinement that increases vegetation coverage while preserving the fixed endpoint and one-cell-per-step rule.",
      },
    },
  },
  low_economic: {
    fallback: {
      title: "I increased low-economic sensing",
      detail: "I use available slack to add visits to low-economic target cells, but I keep the fixed trip endpoints and validate the revised route against local movement and the allowed time horizon.",
    },
    participants: {
      "566-20080206": {
        title: "I used eight spare steps for low-economic coverage",
        detail: "I travel from (5, 4) at t=0 to (12, 4) at t=15. The direct eastbound route takes only seven steps, leaving me eight residual steps to respond to the low-economic sensing request. I first tried a north-and-east route through (5, 5), (5, 6), (5, 7), and (7, 7), but diagonal transitions later in that proposal failed the four-neighbour check. I then repaired the trip to move stepwise along the y=5 corridor through (5, 5), (6, 5), and onward to (12, 5), before returning to (12, 4). That feasible route lets me add low-economic observations while preserving my fixed endpoint and the full t=15 horizon.",
      },
      "2131-20080206": {
        title: "I used my detour budget near the target corridor",
        detail: "I travel from (7, 2) at t=1 to (4, 6) at t=12, while the direct route leaves four residual steps. My first two refinement attempts returned no usable route, so I kept the fixed endpoint and tried a small middle detour instead of a broad search. I moved from the original corridor near (4, 4) through (3, 4), (3, 5), and (3, 6), which are low-economic cells close to vegetation-rich surroundings, before returning to (4, 6). This uses three spare steps, increases low-economic sensing, and still fits the allowed time window.",
      },
      "9191-20080206": {
        title: "I added an adjacent low-economic loop",
        detail: "I travel from (1, 5) at t=4 to (1, 4) at t=10, so the two-step direct trip leaves five residual steps. I use that slack to move from (1, 5) to (2, 5), then (2, 4), before returning to my destination corridor. These cells are low-economic and carry residential/commercial characteristics that are compatible with my city-dweller preferences. Every transition remains a one-cell move, so I collect extra target observations without changing my endpoint or exceeding the speed limit.",
      },
      "2806-20080206": {
        title: "I turned south before returning north",
        detail: "I travel from (0, 7) at t=6 to (0, 9) at t=13. The direct vertical trip leaves five residual steps, so I use a short southward excursion to the low-economic cell (0, 6) before returning north through (0, 7), (0, 8), and (0, 9). My first longer attempt through (0, 4) could not reconnect with a valid neighbouring step and was rejected. I keep the shorter repaired detour because it adds a reachable low-economic observation, respects one-cell moves, and still reaches my fixed destination within the time horizon.",
      },
      "8411-20080206": {
        title: "I added the reachable low-economic cell",
        detail: "I travel from (1, 0) at t=4 to (2, 2) at t=9, with two residual steps. I first tried to combine my industrial-area preference with a wider low-economic detour, but the move from (2, 0) to (1, 1) was diagonal and failed the local-movement check. I repaired the route to go stepwise through (1, 1), (2, 1), and then (2, 2). The cell (2, 1) is low-economic, so I gain the requested observation while keeping every move feasible and arriving at my fixed endpoint on time.",
      },
    },
  },
};
