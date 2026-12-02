# search.py
# ---------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
#
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


"""
In search.py, you will implement generic search algorithms which are called by
Pacman agents (in searchAgents.py).
"""

import util


class SearchProblem:
    """
    This class outlines the structure of a search problem, but doesn't implement
    any of the methods (in object-oriented terminology: an abstract class).

    You do not need to change anything in this class, ever.
    """

    def getStartState(self):
        """
        Returns the start state for the search problem.
        """
        util.raiseNotDefined()

    def isGoalState(self, state):
        """
          state: Search state

        Returns True if and only if the state is a valid goal state.
        """
        util.raiseNotDefined()

    def getSuccessors(self, state):
        """
          state: Search state

        For a given state, this should return a list of triples, (successor,
        action, stepCost), where 'successor' is a successor to the current
        state, 'action' is the action required to get there, and 'stepCost' is
        the incremental cost of expanding to that successor.
        """
        util.raiseNotDefined()

    def getCostOfActions(self, actions):
        """
         actions: A list of actions to take

        This method returns the total cost of a particular sequence of actions.
        The sequence must be composed of legal moves.
        """
        util.raiseNotDefined()


def tinyMazeSearch(problem):
    """
    Returns a sequence of moves that solves tinyMaze.  For any other maze, the
    sequence of moves will be incorrect, so only use this for tinyMaze.
    """
    from game import Directions

    s = Directions.SOUTH
    w = Directions.WEST
    return [s, s, w, s, w, w, s, w]


def dfs_helper(problem, path: util.Stack, visited):
    successors = None
    if path.isEmpty():
        successors = problem.getSuccessors(problem.getStartState())
        visited.append(problem.getStartState())
    else:
        successors = problem.getSuccessors(path.list[-1][0])
    if len(successors) == 0:
        return None
    for s in successors:
        if s[0] in visited:
            continue
        elif problem.isGoalState(s[0]):
            path.push(s)
            return path
        else:
            path_clone = util.Stack()
            path_clone.list = path.list.copy()
            path_clone.push(s)
            visited.append(s[0])
            res = dfs_helper(problem, path_clone, visited)
            if res is not None:
                return res

    return None


def depthFirstSearch(problem: SearchProblem):
    """
    Search the deepest nodes in the search tree first.

    Your search algorithm needs to return a list of actions that reaches the
    goal. Make sure to implement a graph search algorithm.

    To get started, you might want to try some of these simple commands to
    understand the search problem that is being passed in:
    """

    """
    """
    "*** YOUR CODE HERE ***"
    path = util.Stack()
    if problem.isGoalState(problem.getStartState()):
        return []
    res = dfs_helper(problem, path, [])
    if res is None:
        return []
    final_list = []
    while res.isEmpty() == False:
        final_list.append(res.pop()[1])
    final_list.reverse()
    return final_list


def bfs_helper(problem, queue: util.Queue, visited, path):
    elem = queue.pop()
    if problem.isGoalState(elem):
        return path
    successors = problem.getSuccessors(elem)
    if len(successors) == 0:
        return []
    for s in successors:
        if s[0] in visited:
            continue
        else:
            queue.push(s[0])

    for s in successors:
        if s[0] in visited:
            continue
        visited.append(s[0])
        path_clone = path.copy()
        path_clone.append(s[1])
        res = bfs_helper(problem, queue, visited, path_clone)
        if len(res) != 0:
            return res

    return []


def breadthFirstSearch(problem: SearchProblem):
    """Search the shallowest nodes in the search tree first."""
    "*** YOUR CODE HERE ***"
    queue = util.Queue()
    queue.push(problem.getStartState())
    path = []
    path_helper = {}
    visited = [problem.getStartState()]
    while True:
        elem = queue.pop()
        if problem.isGoalState(elem):
            break
        successors = problem.getSuccessors(elem)
        if len(successors) == 0:
            path.remove()
            continue
        for s in successors:
            if s[0] in visited:
                continue
            else:
                queue.push(s[0])

        for s in successors:
            if s[0] in visited:
                continue
            visited.append(s[0])
            path.append(s[1])
            path_helper.push(s[0], s[1])

    return path


def uniformCostSearch(problem: SearchProblem):
    """Search the node of least total cost first."""
    "*** YOUR CODE HERE ***"
    util.raiseNotDefined()


def nullHeuristic(state, problem=None):
    """
    A heuristic function estimates the cost from the current state to the nearest
    goal in the provided SearchProblem.  This heuristic is trivial.
    """
    return 0


def aStarSearch(problem: SearchProblem, heuristic=nullHeuristic):
    """Search the node that has the lowest combined cost and heuristic first."""
    "*** YOUR CODE HERE ***"
    util.raiseNotDefined()


# Abbreviations
bfs = breadthFirstSearch
dfs = depthFirstSearch
astar = aStarSearch
ucs = uniformCostSearch
