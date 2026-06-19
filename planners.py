import numpy as np
import time

import environment
from RRTTree import RRTTree

class RRT_STAR(object):
    def __init__(self, max_step_size, max_itr, bb,itr_no_goal_limit=250):
        self.max_step_size = max_step_size
        self.max_itr = max_itr
        self.bb = bb
        self.tree = RRTTree(bb)
        # testing variables
        self.t_curr = 0
        self.itr_no_goal_limit = itr_no_goal_limit
        self.sample_rotation = 0.1
        # self.TWO_PI = 2 * math.pi
        self.last_cost = -1
        self.last_ratio = 1


        # for update statistics
        if self.max_itr is not None:
            self.best_cost_per_iter = np.full(self.max_itr, np.inf)
            self.success_per_iter = np.zeros(self.max_itr)
        else:
            self.best_cost_per_iter = []
            self.success_per_iter = []
        self.best_cost_per_t = []
        self.success_per_t = []

    def find_path(self, start_conf, goal_conf,manipulator=None,repeated=False):
        # TODO: HW3 3
        if not repeated:
            self.tree = RRTTree(self.bb)
        i = 0
        goal_found=0
        t1 = time.time()
        d = len(start_conf)
        start_node_id=self.tree.AddVertex(start_conf)  # use new tree AddVertex
        self.active_id=manipulator

        while True:
            # timeout / iteration limits
            if hasattr(self, "timeout") and self.timeout:
                if time.time() - t1 > self.timeout:
                    break
            if self.max_itr is not None and i > self.max_itr:
                break

            # sample random configuration
            rand_config = self.bb.sample_random_config(goal_prob=self.bb.goal_prob,goal_conf=goal_conf)
            #found nearest neighbor
            near_id, near_vertex = self.tree.GetNearestVertex(rand_config)
            near_config = near_vertex.state
            #extend
            new_config = self.extend(near_config, rand_config)
            if new_config is None:
                i += 1
                continue
            #check collision
            if self.bb.edge_validity_checker(near_config, new_config,self.active_id):
                #add to tree
                new_id = self.tree.AddVertex(new_config)
                edge_cost = self.bb.compute_distance(near_config, new_config)
                self.tree.AddEdge(near_id, new_id, edge_cost)
                #check if goal reached
                if np.allclose(new_config, goal_conf):
                    break


                # k-nearest rewiring
                n_vertices = len(self.tree.vertices)
                k_i = int(np.ceil(2 * (1 + 1 / d) * np.log(n_vertices)))
                k_i = max(1, min(k_i, n_vertices - 1))
                #get neighbors
                x_near_ids, _ = self.tree.GetKNN(new_config, k_i)

                new_vertex = self.tree.vertices[new_id]
                #iterate over neighbors
                for n_id in x_near_ids:
                    n_id = int(n_id)
                    if n_id == new_id: continue
                    if n_id == 0: continue
                    #get neighbor distance
                    neighbor = self.tree.vertices[n_id]
                    dist = self.bb.compute_distance(new_config, neighbor.state)
                    #check if neighbor is a better parent for the new node
                    potential_neighbor_cost = neighbor.cost + dist
                    #check costs
                    if potential_neighbor_cost < new_vertex.cost:
                        #check edge validity
                        if self.bb.edge_validity_checker(neighbor.state, new_config, self.active_id):
                            self.rewire(new_id, n_id, potential_neighbor_cost)
                            # update new_vertex
                            new_vertex = self.tree.vertices[new_id]
                    #check if new node is better parent to neighbor
                    potential_new_cost = new_vertex.cost + dist
                    #check costs
                    if potential_new_cost < neighbor.cost:
                        #check edge validity
                        if self.bb.edge_validity_checker(new_config, neighbor.state, self.active_id):
                            self.rewire(n_id, new_id, potential_new_cost)


            i += 1

        # build path
        plan = []
        goal_id = None
        # find goal vertex
        for vid, vertex in self.tree.vertices.items():
            if np.allclose(vertex.state, goal_conf):
                goal_id = vid
                break
        if goal_id is None:
            print("No plan found")
            return None

        #back track path
        current = goal_id
        while current != 0:
            plan.append(self.tree.vertices[current].state)
            current = self.tree.edges[current]
        plan.append(start_conf)
        plan.reverse()
        self.last_cost = self.tree.vertices[goal_id].cost
        return np.array(plan), self.last_cost

    def rewire(self, n_id, new_id,new_cost):
        #get vertices nodes
        x_near = self.tree.vertices[n_id] #child
        new_parent = self.tree.vertices[new_id] #new parent
        #remove edge from old parent
        old_parent_id = self.tree.edges.get(n_id)
        if old_parent_id is not None:
            old_parent_node = self.tree.vertices[old_parent_id]
            # remove edge from old parent
            if x_near in old_parent_node.children:
                old_parent_node.children.remove(x_near)
        #add to new parent
        new_parent.children.add(x_near)
        self.tree.edges[n_id] = new_id
        #update costs
        x_near.set_cost(new_cost)
        self.propagate_costs(x_near)


    def propagate_costs(self, vertex):
        """
           Recursively update the costs of all descendants of the given vertex.
           """

        # iterate over all children of this vertex and set cost
        for child_node in vertex.children:
            dist = self.bb.compute_distance(vertex.state, child_node.state)
            child_node.set_cost(vertex.cost + dist)
            self.propagate_costs(child_node)


    def extend(self, x_near, x_random):
        '''
        Implement the Extend method
        @param x_near - Nearest Neighbor
        @param x_random - random sampled configuration
        return the extended configuration
        '''
        # TODO: HW3 3
        vec = x_random - x_near
        dist = self.bb.compute_distance(x_near, x_random)
        eta = self.max_step_size

        if dist <= eta:
            new_config = x_random
        else:
            new_config = x_near + vec / dist * eta

        if self.bb.config_validity_checker(new_config,self.active_id):
            return new_config
        return None

