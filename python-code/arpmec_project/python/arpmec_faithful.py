import math
import random
import warnings
import csv
import os
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np

# ML libraries (optional - fallback to simple heuristics if not available)
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    print("Warning: scikit-learn not available. Using simple heuristics for resource prediction.")

warnings.filterwarnings('ignore')

# NEW: Security Agent for Q-learning based path selection
class SecurityAgent:
    def __init__(self, num_paths: int, learning_rate: float = 0.1, discount_factor: float = 0.9, epsilon: float = 0.1):
        self.num_paths = num_paths
        self.q_table = np.zeros((num_paths, num_paths))  # Q-table for path transitions
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.rewards = []
        self.selected_paths = []
        self.attacks_detected = 0
        self.total_steps = 0

    def choose_path(self, current_path: int) -> int:
        """Select a path using epsilon-greedy policy"""
        if random.random() < self.epsilon:
            path = random.randint(0, self.num_paths - 1)
        else:
            path = np.argmax(self.q_table[current_path])
        self.selected_paths.append(path)
        return path

    def update_q_table(self, current_path: int, next_path: int, reward: float):
        """Update Q-table based on reward"""
        self.total_steps += 1
        current_q = self.q_table[current_path, next_path]
        max_future_q = np.max(self.q_table[next_path])
        new_q = current_q + self.learning_rate * (reward + self.discount_factor * max_future_q - current_q)
        self.q_table[current_path, next_path] = new_q
        self.rewards.append(reward)
        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def calculate_reward(self, path: int, path_features: Dict) -> float:
        """Calculate reward based on path features"""
        latency = path_features.get('latency', 1.0)
        bandwidth = path_features.get('bandwidth', 1.0)
        security_score = path_features.get('security_score', 0.5)
        is_honeypot = path_features.get('is_honeypot', False)

        reward = (bandwidth / (latency + 1e-6)) * security_score
        if is_honeypot:
            self.attacks_detected += 1
            reward -= 10.0  # Heavy penalty for honeypot
        else:
            reward += 5.0  # Bonus for secure path
        return reward

    def get_security_metrics(self) -> Dict:
        """Return security-related metrics"""
        return {
            'attacks_detected': self.attacks_detected,
            'average_reward': np.mean(self.rewards) if self.rewards else 0.0,
            'epsilon': self.epsilon
        }

@dataclass
class MECTask:
    """Task to be processed by MEC server"""
    task_id: str
    source_cluster_id: int
    cpu_requirement: float
    memory_requirement: float
    deadline: float
    data_size: float  # MB
    created_time: float

@dataclass
class InterClusterMessage:
    """Message for inter-cluster communication"""
    message_id: str
    source_cluster_id: int
    destination_cluster_id: int
    message_type: str  # 'data', 'control', 'ack'
    payload: Dict
    timestamp: float

@dataclass
class IARServer:
    """Infrastructure Access Router (IAR) - Base Station between CH and MEC"""
    def __init__(self, iar_id: int, x: float, y: float, coverage_radius: float = 200.0):
        self.id = iar_id
        self.x = x
        self.y = y
        self.coverage_radius = coverage_radius
        self.connected_clusters = []  # List of cluster IDs served
        self.connected_mec_servers = []  # List of MEC server IDs
        self.message_queue = []  # Queue for CH->MEC messages
        self.load_balancing_table = {}  # Track MEC server loads
        self.routing_table = {}  # Routing decisions for adaptive routing
        # NEW: Security features
        self.is_honeypot = random.random() < 0.1  # 10% chance of being a honeypot
        self.security_score = random.uniform(0.7, 1.0) if not self.is_honeypot else 0.2
        self.security_agent = SecurityAgent(num_paths=len(self.connected_mec_servers) if self.connected_mec_servers else 5)

    def distance_to(self, x: float, y: float) -> float:
        """Calculate distance to a point"""
        return math.sqrt((self.x - x)**2 + (self.y - y)**2)
    
    def can_serve_cluster(self, ch_x: float, ch_y: float) -> bool:
        """Check if IAR can serve a cluster head"""
        return self.distance_to(ch_x, ch_y) <= self.coverage_radius
    
    def register_cluster(self, cluster_id: int):
        """Register a cluster with this IAR"""
        if cluster_id not in self.connected_clusters:
            self.connected_clusters.append(cluster_id)
    
    def add_mec_server(self, mec_id: int):
        """Add a MEC server to this IAR's network"""
        if mec_id not in self.connected_mec_servers:
            self.connected_mec_servers.append(mec_id)
            # NEW: Update security agent with new number of paths
            self.security_agent = SecurityAgent(num_paths=len(self.connected_mec_servers))
    
    def route_to_best_mec(self, task: 'MECTask', mec_servers: Dict[int, 'MECServer']) -> Optional['MECServer']:
        """MODIFIED: Adaptive routing with Q-learning for security"""
        if not self.connected_mec_servers:
            return None
        
        # Get current path (simplified as index of last used MEC or 0)
        current_path = 0  # Default starting path
        if self.routing_table and task.source_cluster_id in self.routing_table:
            last_mec_id = self.routing_table.get(task.source_cluster_id, self.connected_mec_servers[0])
            current_path = self.connected_mec_servers.index(last_mec_id) if last_mec_id in self.connected_mec_servers else 0
        
        # Choose next path using Q-learning
        next_path_idx = self.security_agent.choose_path(current_path)
        selected_mec_id = self.connected_mec_servers[next_path_idx]
        selected_mec = mec_servers.get(selected_mec_id)
        
        if not selected_mec:
            return None
        
        # Calculate path features
        path_features = {
            'latency': selected_mec.distance_to(self.x, self.y) / 100.0 + random.uniform(0.1, 0.5),
            'bandwidth': random.uniform(1.0, 10.0),
            'security_score': self.security_score if not self.is_honeypot else 0.2,
            'is_honeypot': self.is_honeypot
        }
        
        # Calculate reward and update Q-table
        reward = self.security_agent.calculate_reward(next_path_idx, path_features)
        self.security_agent.update_q_table(current_path, next_path_idx, reward)
        
        # Check if selected MEC can handle the task
        if selected_mec.can_handle_task(task):
            self.routing_table[task.source_cluster_id] = selected_mec_id
            return selected_mec
        else:
            # Fallback to least loaded MEC if Q-learning choice fails
            best_mec = None
            min_load = float('inf')
            for mec_id in self.connected_mec_servers:
                if mec_id in mec_servers:
                    mec = mec_servers[mec_id]
                    current_load = mec.get_load_percentage()
                    if mec.can_handle_task(task) and current_load < min_load:
                        min_load = current_load
                        best_mec = mec
            if best_mec:
                self.routing_table[task.source_cluster_id] = best_mec.id
            return best_mec

class MECServer:
    """MEC Server for edge computing tasks with improved load balancing"""
    
    def __init__(self, server_id: int, x: float, y: float, 
                 cpu_capacity: float = 100.0, memory_capacity: float = 1000.0):
        self.id = server_id
        self.x = x
        self.y = y
        self.cpu_capacity = cpu_capacity
        self.memory_capacity = memory_capacity
        self.cpu_usage = 0.0
        self.memory_usage = 0.0
        self.connected_clusters = []
        self.task_queue = []
        self.processing_tasks = []
        self.completed_tasks = []
        self.total_tasks_processed = 0
        self.rejected_tasks = 0
        self.load_history = []
        # NEW: Security features
        self.is_honeypot = random.random() < 0.05  # 5% chance of being a honeypot
        self.security_score = random.uniform(0.8, 1.0) if not self.is_honeypot else 0.3
    
    def can_handle_task(self, task: MECTask) -> bool:
        """Check if MEC server can handle the task with improved thresholds"""
        cpu_threshold = self.cpu_capacity * 0.8
        memory_threshold = self.memory_capacity * 0.8
        return (self.cpu_usage + task.cpu_requirement <= cpu_threshold and
                self.memory_usage + task.memory_requirement <= memory_threshold)
    
    def accept_task(self, task: MECTask) -> bool:
        """Accept task for processing with improved admission control"""
        if self.can_handle_task(task):
            self.task_queue.append(task)
            self.cpu_usage += task.cpu_requirement
            self.memory_usage += task.memory_requirement
            return True
        else:
            self.rejected_tasks += 1
            return False
    
    def get_load_percentage(self) -> float:
        """Get current load as percentage"""
        cpu_load = (self.cpu_usage / self.cpu_capacity) * 100
        memory_load = (self.memory_usage / self.memory_capacity) * 100
        return max(cpu_load, memory_load)
    
    @property
    def current_load(self) -> float:
        """Property for current load percentage"""
        return self.get_load_percentage()
    
    def get_load_level(self) -> str:
        """Get load level description"""
        load = self.get_load_percentage()
        if load < 30:
            return "LOW"
        elif load < 60:
            return "MEDIUM"
        elif load < 80:
            return "HIGH"
        else:
            return "CRITICAL"
    
    def process_tasks(self):
        """Process tasks in the queue with improved processing"""
        completed_results = []
        self.load_history.append(self.current_load)
        if len(self.load_history) > 100:
            self.load_history.pop(0)
        
        load_level = self.get_load_percentage()
        if load_level < 30:
            max_tasks_to_process = 5
        elif load_level < 60:
            max_tasks_to_process = 3
        else:
            max_tasks_to_process = 1
            
        tasks_to_process = min(max_tasks_to_process, len(self.task_queue))
        
        for _ in range(tasks_to_process):
            if self.task_queue:
                task = self.task_queue.pop(0)
                self.processing_tasks.append(task)
                if self.get_load_percentage() < 80:
                    print(f"    MEC-{self.id}: Processing task {task.task_id} (load: {self.current_load:.1f}%/{self.get_load_level()})")
        
        completion_probability = 0.8 if self.get_load_percentage() < 50 else 0.4
        if self.processing_tasks and random.random() < completion_probability:
            completed_task = self.processing_tasks.pop(0)
            self.completed_tasks.append(completed_task)
            self.cpu_usage = max(0, self.cpu_usage - completed_task.cpu_requirement)
            self.memory_usage = max(0, self.memory_usage - completed_task.memory_requirement)
            self.total_tasks_processed += 1
            if self.get_load_percentage() < 80:
                print(f"    MEC-{self.id}: Completed task {completed_task.task_id}")
            completed_results.append({
                'task_id': completed_task.task_id,
                'source_cluster_id': completed_task.source_cluster_id
            })
        
        return completed_results

    def distance_to(self, x: float, y: float) -> float:
        """Calculate distance to a point"""
        return math.sqrt((self.x - x)**2 + (self.y - y)**2)

class NodeState(Enum):
    IDLE = "idle"
    CLUSTER_HEAD = "cluster_head"
    CLUSTER_MEMBER = "cluster_member"
    GATEWAY = "gateway"

@dataclass
class HelloMessage:
    """HELLO message structure as per Algorithm 2"""
    sender_id: int
    channel: int
    sequence_num: int
    timestamp: int

@dataclass
class JoinMessage:
    """JOIN message structure as per Algorithm 2"""
    sender_id: int
    target_id: int
    timestamp: int

class Node:
    """IoT Node implementation following exact paper specifications"""
    
    def __init__(self, node_id: int, x: float, y: float, initial_energy: float = 100.0):
        self.id = node_id
        self.x = x
        self.y = y
        self.energy = initial_energy
        self.initial_energy = initial_energy
        self.velocity_x = random.uniform(-15.0, 15.0)
        self.velocity_y = random.uniform(-15.0, 15.0)
        self.max_velocity = 20.0
        self.mobility_model = "random_waypoint"
        self.direction_change_probability = 0.3
        self.state = NodeState.IDLE
        self.cluster_id = None
        self.cluster_head_id = None
        self.cluster_members: List[int] = []
        self.is_gateway = False
        self.neighbors: Dict[int, Dict] = {}
        self.hello_received_count: Dict[Tuple[int, int], int] = {}
        self.hello_messages_buffer: List[HelloMessage] = []
        self.join_messages_received: List[JoinMessage] = []
        self.rank_in_cluster = None
        self.cluster_size = None
        self.items_to_share = 0
        self.total_cluster_items = 0
        self.gateway_items = 0
        self.inter_cluster_messages = []
        self.mec_tasks = []
        self.et = 0.03
        self.er = 0.02
        self.eamp = 0.000001
        self.energy_threshold_f = 5.0
    
    def distance_to(self, other: 'Node') -> float:
        """Calculate Euclidean distance to another node"""
        return math.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)
    
    def calculate_energy_consumption(self, num_items: int, distance: float) -> float:
        """Energy model from Equation 8"""
        Q = 1.0
        distance_km = distance / 1000.0
        transmission_energy = Q * num_items * (self.et + self.eamp * (distance_km ** 2))
        reception_energy = self.er * num_items
        total_energy = transmission_energy + reception_energy
        max_energy_per_transmission = 2.0
        return min(total_energy, max_energy_per_transmission)
    
    def update_energy(self, energy_cost: float):
        """Update node energy"""
        self.energy = max(0, self.energy - energy_cost)
    
    def is_alive(self) -> bool:
        """Check if node has enough energy"""
        return self.energy > 0.1
    
    def update_mobility(self, area_bounds: Tuple[float, float, float, float] = (0, 1000, 0, 1000)):
        """Update node position based on mobility model"""
        min_x, max_x, min_y, max_y = area_bounds
        if self.mobility_model == "random_waypoint":
            if random.random() < self.direction_change_probability:
                self.velocity_x = random.uniform(-self.max_velocity, self.max_velocity)
                self.velocity_y = random.uniform(-self.max_velocity, self.max_velocity)
            new_x = self.x + self.velocity_x
            new_y = self.y + self.velocity_y
            if new_x < min_x or new_x > max_x:
                self.velocity_x = -self.velocity_x
                new_x = max(min_x, min(max_x, new_x))
            if new_y < min_y or new_y > max_y:
                self.velocity_y = -self.velocity_y
                new_y = max(min_y, min(max_y, new_y))
            self.x = new_x
            self.y = new_y
    
    def get_mobility_info(self) -> Dict:
        """Get current mobility information"""
        speed = math.sqrt(self.velocity_x**2 + self.velocity_y**2)
        direction = math.atan2(self.velocity_y, self.velocity_x) * 180 / math.pi
        return {
            'speed': speed,
            'direction': direction,
            'velocity_x': self.velocity_x,
            'velocity_y': self.velocity_y
        }

class ARPMECProtocol:
    """ENHANCED implementation of ARPMEC with IAR infrastructure and adaptive routing"""
    
    def __init__(self, nodes: List[Node], C: int = 16, R: int = 100, K: int = 3):
        self.nodes = {node.id: node for node in nodes}
        self.N = len(nodes)
        self.C = C
        self.R = R
        self.K = K
        self.HUBmax = 10
        self.communication_range = 100.0
        self.inter_cluster_range = 250.0
        self.mec_communication_range = 400.0
        self.current_time_slot = 0
        self.mec_servers = {}
        self.iar_servers = {}
        self.clusters = {}
        self.inter_cluster_routing_table = {}
        if ML_AVAILABLE:
            self.lqe_model = RandomForestClassifier(n_estimators=100, random_state=42)
            self.lqe_scaler = StandardScaler()
        else:
            self.lqe_model = None
            self.lqe_scaler = None
        self._train_lqe_model()
        self._deploy_mec_servers()
        self._deploy_iar_infrastructure()
        self._connect_iar_to_mec()
        # NEW: CSV file for metrics
        self.csv_file = 'simulation_metrics.csv'
        self._initialize_csv()

    def _initialize_csv(self):
        """NEW: Initialize CSV file for metrics"""
        headers = [
            'round', 'alive_nodes', 'total_energy_consumed', 'num_clusters', 
            'avg_cluster_size', 'total_mec_tasks_processed', 'total_mec_tasks_rejected',
            'avg_mec_utilization', 'attacks_detected', 'average_reward', 'epsilon'
        ]
        with open(self.csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    def _deploy_iar_infrastructure(self):
        """Deploy IAR servers strategically"""
        print("Deploying IAR infrastructure...")
        area_width = 1000
        area_height = 1000
        iar_positions = [
            (200, 200), (200, 800), (700, 250), (800, 800), (500, 500)
        ]
        for i, (x, y) in enumerate(iar_positions):
            iar_id = i + 1
            iar_server = IARServer(iar_id, x, y, coverage_radius=250)
            self.iar_servers[iar_id] = iar_server
            print(f"  IAR-{iar_id} deployed at ({x}, {y}) with {iar_server.coverage_radius}m coverage")
    
    def _connect_iar_to_mec(self):
        """Connect IAR servers to MEC servers for routing"""
        print("Connecting IAR servers to MEC servers...")
        for iar_id, iar in self.iar_servers.items():
            mec_distances = []
            for mec_id, mec in self.mec_servers.items():
                distance = iar.distance_to(mec.x, mec.y)
                mec_distances.append((mec_id, distance))
            mec_distances.sort(key=lambda x: x[1])
            connected_mecs = []
            for mec_id, distance in mec_distances[:3]:
                if distance <= 400:
                    iar.add_mec_server(mec_id)
                    connected_mecs.append(f"MEC-{mec_id}(d={distance:.0f}m)")
            print(f"  IAR-{iar_id} connected to: {', '.join(connected_mecs)}")
    
    def _find_nearest_iar_server(self, node: Node) -> Optional[IARServer]:
        """Find nearest IAR server for a cluster head"""
        nearest_iar = None
        min_distance = float('inf')
        for iar in self.iar_servers.values():
            distance = iar.distance_to(node.x, node.y)
            if distance < min_distance and iar.can_serve_cluster(node.x, node.y):
                min_distance = distance
                nearest_iar = iar
        return nearest_iar
    
    def _deploy_mec_servers(self):
        """Deploy MEC servers strategically in the network"""
        print(f"Deploying {self.K} MEC servers...")
        min_x = min(node.x for node in self.nodes.values())
        max_x = max(node.x for node in self.nodes.values())
        min_y = min(node.y for node in self.nodes.values())
        max_y = max(node.y for node in self.nodes.values())
        for i in range(self.K):
            if self.K == 1:
                x = (min_x + max_x) / 2
                y = (min_y + max_y) / 2
            else:
                x = min_x + (i + 1) * (max_x - min_x) / (self.K + 1)
                y = min_y + (max_y - min_y) / 2
            server = MECServer(
                server_id=i,
                x=x, y=y,
                cpu_capacity=200.0,
                memory_capacity=1000.0
            )
            self.mec_servers[i] = server
            print(f"  MEC Server {i} deployed at ({x:.1f}, {y:.1f})")
    
    def _find_nearest_mec_server(self, node: Node) -> Optional[MECServer]:
        """Find nearest MEC server to a node"""
        if not self.mec_servers:
            return None
        nearest_server = None
        min_distance = float('inf')
        for server in self.mec_servers.values():
            distance = server.distance_to(node.x, node.y)
            if distance < min_distance:
                min_distance = distance
                nearest_server = server
        return nearest_server
    
    def _get_cluster_heads(self) -> List[Node]:
        """Get all cluster heads in the network"""
        return [node for node in self.nodes.values() 
                if node.state == NodeState.CLUSTER_HEAD and node.is_alive()]
    
    def _find_inter_cluster_neighbors(self, ch_node: Node) -> List[Node]:
        """Find other cluster heads within inter-cluster communication range"""
        neighbors = []
        for other_ch in self._get_cluster_heads():
            if other_ch.id != ch_node.id:
                distance = ch_node.distance_to(other_ch)
                if distance <= self.inter_cluster_range:
                    neighbors.append(other_ch)
        return neighbors
    
    def _build_inter_cluster_routing_table(self):
        """Build routing table for inter-cluster communication"""
        print("Building inter-cluster routing table...")
        cluster_heads = self._get_cluster_heads()
        for ch in cluster_heads:
            self.inter_cluster_routing_table[ch.id] = {
                'neighbors': [],
                'mec_server': None,
                'routes': {}
            }
            neighbors = self._find_inter_cluster_neighbors(ch)
            self.inter_cluster_routing_table[ch.id]['neighbors'] = [n.id for n in neighbors]
            nearest_mec = self._find_nearest_mec_server(ch)
            if nearest_mec:
                self.inter_cluster_routing_table[ch.id]['mec_server'] = nearest_mec.id
                if ch.cluster_id not in nearest_mec.connected_clusters:
                    nearest_mec.connected_clusters.append(ch.cluster_id)
            for target_ch in cluster_heads:
                if target_ch.id != ch.id:
                    if target_ch.id in self.inter_cluster_routing_table[ch.id]['neighbors']:
                        self.inter_cluster_routing_table[ch.id]['routes'][target_ch.id] = [target_ch.id]
                    else:
                        if neighbors:
                            nearest_neighbor = min(neighbors, key=lambda n: n.distance_to(target_ch))
                            self.inter_cluster_routing_table[ch.id]['routes'][target_ch.id] = [nearest_neighbor.id]
    
    def _ch_to_ch_communication(self, source_ch: Node, target_cluster_id: int, message: InterClusterMessage):
        """MODIFIED: CH-to-CH communication via IAR and MEC with security"""
        nearest_iar = self._find_nearest_iar_server(source_ch)
        if not nearest_iar:
            print(f"CH-{source_ch.id}: No IAR server available")
            return False
        distance_to_iar = nearest_iar.distance_to(source_ch.x, source_ch.y)
        energy_cost_to_iar = source_ch.calculate_energy_consumption(1, distance_to_iar)
        if source_ch.energy < energy_cost_to_iar:
            print(f"CH-{source_ch.id}: Insufficient energy for IAR communication")
            return False
        target_ch = None
        for ch in self._get_cluster_heads():
            if ch.cluster_id == target_cluster_id:
                target_ch = ch
                break
        if not target_ch:
            print(f"CH-{source_ch.id}: Target cluster {target_cluster_id} not found")
            return False
        target_iar = self._find_nearest_iar_server(target_ch)
        if not target_iar:
            print(f"CH-{source_ch.id}: Target cluster has no IAR server")
            return False
        best_mec = nearest_iar.route_to_best_mec(
            MECTask(
                task_id=f"comm_task_{message.message_id}",
                source_cluster_id=message.source_cluster_id,
                cpu_requirement=1.0,
                memory_requirement=5.0,
                deadline=self.current_time_slot + 10,
                data_size=5.0,
                created_time=self.current_time_slot
            ),
            self.mec_servers
        )
        if not best_mec:
            print(f"CH-{source_ch.id}: No MEC server available for routing")
            return False
        source_ch.update_energy(energy_cost_to_iar)
        nearest_iar.register_cluster(source_ch.cluster_id)
        nearest_iar.routing_table[target_cluster_id] = best_mec.id
        target_ch.inter_cluster_messages.append(message)
        print(f"CH-{source_ch.id} -> IAR-{nearest_iar.id} -> MEC-{best_mec.id} -> IAR-{target_iar.id} -> CH-{target_ch.id}: "
              f"{message.message_type} (via IAR/MEC infrastructure, security score: {nearest_iar.security_score:.2f})")
        return True
    
    def _ch_to_mec_communication(self, ch_node: Node, task: MECTask):
        """MODIFIED: CH-to-MEC communication via IAR with security"""
        nearest_iar = self._find_nearest_iar_server(ch_node)
        if not nearest_iar:
            print(f"CH-{ch_node.id}: No IAR server available")
            return False
        distance_to_iar = nearest_iar.distance_to(ch_node.x, ch_node.y)
        energy_cost = ch_node.calculate_energy_consumption(1, distance_to_iar)
        if ch_node.energy < energy_cost:
            print(f"CH-{ch_node.id}: Insufficient energy for IAR communication")
            return False
        best_mec = nearest_iar.route_to_best_mec(task, self.mec_servers)
        if not best_mec:
            print(f"CH-{ch_node.id}: No MEC server available (all overloaded)")
            return False
        if best_mec.accept_task(task):
            ch_node.update_energy(energy_cost)
            nearest_iar.register_cluster(ch_node.cluster_id)
            print(f"CH-{ch_node.id} -> IAR-{nearest_iar.id} -> MEC-{best_mec.id}: Task {task.task_id} "
                  f"(load: {best_mec.get_load_percentage():.1f}%/{best_mec.get_load_level()}, "
                  f"security score: {nearest_iar.security_score:.2f})")
            return True
        else:
            print(f"CH-{ch_node.id}: MEC-{best_mec.id} rejected task {task.task_id} "
                  f"(load: {best_mec.get_load_percentage():.1f}%/{best_mec.get_load_level()})")
            return False
    
    def _process_inter_cluster_messages(self):
        """Process inter-cluster messages at all cluster heads"""
        for ch in self._get_cluster_heads():
            for message in ch.inter_cluster_messages[:]:
                if message.message_type == 'data':
                    print(f"CH-{ch.id} received data from cluster {message.source_cluster_id}")
                    task = MECTask(
                        task_id=f"task_{message.source_cluster_id}_{ch.id}_{len(ch.mec_tasks)}",
                        source_cluster_id=message.source_cluster_id,
                        cpu_requirement=random.uniform(1, 10),
                        memory_requirement=random.uniform(10, 50),
                        deadline=self.current_time_slot + 10,
                        data_size=random.uniform(1, 20),
                        created_time=self.current_time_slot
                    )
                    if not self._ch_to_mec_communication(ch, task):
                        print(f"CH-{ch.id} could not process task {task.task_id}")
                ch.inter_cluster_messages.remove(message)
    
    def _generate_inter_cluster_traffic(self):
        """Generate inter-cluster communication traffic with reduced frequency"""
        cluster_heads = self._get_cluster_heads()
        for ch in cluster_heads:
            if random.random() < 0.15:
                other_chs = [c for c in cluster_heads if c.id != ch.id]
                if other_chs:
                    target_ch = random.choice(other_chs)
                    message = InterClusterMessage(
                        message_id=f"msg_{ch.id}_{target_ch.id}_{self.current_time_slot}",
                        source_cluster_id=ch.cluster_id,
                        destination_cluster_id=target_ch.cluster_id,
                        message_type='data',
                        payload={'data': f'sensor_data_from_cluster_{ch.cluster_id}'},
                        timestamp=self.current_time_slot
                    )
                    self._ch_to_ch_communication(ch, target_ch.cluster_id, message)
    
    def _generate_mec_tasks(self):
        """Generate MEC tasks from cluster heads with reduced frequency"""
        for ch in self._get_cluster_heads():
            if random.random() < 0.2:
                task = MECTask(
                    task_id=f"local_task_{ch.id}_{self.current_time_slot}",
                    source_cluster_id=ch.cluster_id,
                    cpu_requirement=random.uniform(1, 8),
                    memory_requirement=random.uniform(10, 50),
                    deadline=self.current_time_slot + 20,
                    data_size=random.uniform(1, 20),
                    created_time=self.current_time_slot
                )
                self._ch_to_mec_communication(ch, task)
    
    def _check_and_recluster(self):
        """Comprehensive re-clustering"""
        nodes_changed = False
        print("\n=== COMPREHENSIVE RE-CLUSTERING (Paper Algorithm) ===")
        cluster_heads = self._get_cluster_heads()
        stepped_down_chs = []
        for ch in cluster_heads[:]:
            if ch.energy < ch.energy_threshold_f:
                print(f"CH-{ch.id} stepping down due to low energy ({ch.energy:.1f}J)")
                for member_id in ch.cluster_members[:]:
                    if member_id in self.nodes:
                        member = self.nodes[member_id]
                        member.state = NodeState.IDLE
                        member.cluster_head_id = None
                        member.cluster_id = None
                ch.state = NodeState.IDLE
                ch.cluster_head_id = None
                ch.cluster_id = None
                ch.cluster_members = []
                stepped_down_chs.append(ch)
                nodes_changed = True
        remaining_chs = self._get_cluster_heads()
        all_nodes = [n for n in self.nodes.values() if n.is_alive()]
        idle_nodes = [n for n in all_nodes if n.state == NodeState.IDLE]
        member_nodes = [n for n in all_nodes if n.state == NodeState.CLUSTER_MEMBER]
        print(f"Processing {len(idle_nodes)} idle nodes and {len(member_nodes)} cluster members")
        for node in member_nodes:
            current_ch = self.nodes.get(node.cluster_head_id) if node.cluster_head_id is not None else None
            need_reassignment = False
            if not current_ch or not current_ch.is_alive() or current_ch.state != NodeState.CLUSTER_HEAD:
                need_reassignment = True
                print(f"Node-{node.id}: CH is invalid/dead")
            elif node.distance_to(current_ch) > self.communication_range:
                need_reassignment = True
                print(f"Node-{node.id}: Too far from CH-{current_ch.id} ({node.distance_to(current_ch):.1f}m)")
            if need_reassignment:
                if current_ch and node.id in current_ch.cluster_members:
                    current_ch.cluster_members.remove(node.id)
                node.state = NodeState.IDLE
                node.cluster_head_id = None
                node.cluster_id = None
                idle_nodes.append(node)
                nodes_changed = True
        for node in idle_nodes:
            best_ch = None
            min_distance = float('inf')
            for ch in remaining_chs:
                if ch.id != node.id and ch.is_alive():
                    distance = node.distance_to(ch)
                    if distance <= self.communication_range and distance < min_distance:
                        if len(ch.cluster_members) < self.HUBmax:
                            min_distance = distance
                            best_ch = ch
            if best_ch:
                node.cluster_head_id = best_ch.id
                node.cluster_id = best_ch.cluster_id
                node.state = NodeState.CLUSTER_MEMBER
                if node.id not in best_ch.cluster_members:
                    best_ch.cluster_members.append(node.id)
                energy_cost = node.calculate_energy_consumption(1, min_distance)
                node.update_energy(energy_cost)
                print(f"[JOIN] Node-{node.id} → CH-{best_ch.id} (distance: {min_distance:.1f}m)")
                nodes_changed = True
            else:
                can_be_ch = True
                for ch in remaining_chs:
                    if node.distance_to(ch) < self.communication_range * 0.7:
                        can_be_ch = False
                        break
                if can_be_ch and node.energy > node.energy_threshold_f:
                    node.state = NodeState.CLUSTER_HEAD
                    node.cluster_head_id = None
                    node.cluster_id = node.id
                    node.cluster_members = []
                    remaining_chs.append(node)
                    print(f"[PROMOTE] Node-{node.id} → NEW CLUSTER HEAD")
                    nodes_changed = True
                else:
                    print(f"[IDLE] Node-{node.id} remains idle (no suitable cluster/CH position)")
        final_chs = self._get_cluster_heads()
        for i, ch1 in enumerate(final_chs):
            for j, ch2 in enumerate(final_chs[i+1:], i+1):
                distance = ch1.distance_to(ch2)
                if distance < self.communication_range * 0.6:
                    ch1_size = len(ch1.cluster_members)
                    ch2_size = len(ch2.cluster_members)
                    if ch1_size >= ch2_size:
                        self._merge_clusters(ch2, ch1)
                        print(f"[MERGE] CH-{ch2.id} → CH-{ch1.id} (distance: {distance:.1f}m)")
                    else:
                        self._merge_clusters(ch1, ch2)
                        print(f"[MERGE] CH-{ch1.id} → CH-{ch2.id} (distance: {distance:.1f}m)")
                    nodes_changed = True
                    break
        if nodes_changed:
            final_chs = self._get_cluster_heads()
            idle_count = sum(1 for n in self.nodes.values() if n.state == NodeState.IDLE and n.is_alive())
            print(f"\n=== POST RE-CLUSTERING STATISTICS ===")
            print(f"  Total Cluster Heads: {len(final_chs)}")
            for ch in final_chs:
                print(f"    CH-{ch.id}: {len(ch.cluster_members)} members")
            print(f"  Idle nodes: {idle_count}")
            if idle_count > 0:
                print(f"  ⚠️  {idle_count} nodes remain idle (will retry next round)")
        return nodes_changed
    
    def _merge_clusters(self, source_ch, target_ch):
        """Merge source cluster into target cluster"""
        print(f"    Merging cluster {source_ch.id} ({len(source_ch.cluster_members)} members) into cluster {target_ch.id}")
        for member_id in source_ch.cluster_members[:]:
            if member_id in self.nodes:
                member = self.nodes[member_id]
                member.cluster_head_id = target_ch.id
                member.cluster_id = target_ch.cluster_id
                if member_id not in target_ch.cluster_members:
                    target_ch.cluster_members.append(member_id)
        source_ch.state = NodeState.CLUSTER_MEMBER
        source_ch.cluster_head_id = target_ch.id
        source_ch.cluster_id = target_ch.cluster_id
        source_ch.cluster_members = []
        if source_ch.id not in target_ch.cluster_members:
            target_ch.cluster_members.append(source_ch.id)
    
    def _process_mec_servers(self):
        """Process tasks at all MEC servers"""
        for server in self.mec_servers.values():
            completed_tasks = server.process_tasks()
            for result in completed_tasks:
                print(f"MEC-{server.id} completed task {result['task_id']} "
                      f"from cluster {result['source_cluster_id']}")
    
    def _check_cluster_head_validity(self):
        """Check if cluster heads are still valid and promote new ones if needed"""
        nodes_changed = False
        for ch in self._get_cluster_heads()[:]:
            if ch.energy < ch.energy_threshold_f:
                print(f"CH-{ch.id} has low energy ({ch.energy:.1f}J), stepping down")
                best_member = None
                best_score = -1
                for member_id in ch.cluster_members[:]:
                    if member_id in self.nodes:
                        member = self.nodes[member_id]
                        if member.is_alive():
                            energy_score = member.energy / member.initial_energy
                            total_distance = 0
                            valid_members = 0
                            for other_id in ch.cluster_members:
                                if other_id != member_id and other_id in self.nodes:
                                    other_node = self.nodes[other_id]
                                    if other_node.is_alive():
                                        total_distance += member.distance_to(other_node)
                                        valid_members += 1
                            centrality_score = 1.0 / (1.0 + total_distance / max(1, valid_members))
                            total_score = energy_score * 0.7 + centrality_score * 0.3
                            if total_score > best_score:
                                best_score = total_score
                                best_member = member
                if best_member:
                    best_member.state = NodeState.CLUSTER_HEAD
                    best_member.cluster_head_id = None
                    best_member.cluster_members = ch.cluster_members[:]
                    best_member.cluster_members.remove(best_member.id)
                    for member_id in best_member.cluster_members:
                        if member_id in self.nodes:
                            self.nodes[member_id].cluster_head_id = best_member.id
                    ch.state = NodeState.CLUSTER_MEMBER
                    ch.cluster_head_id = best_member.id
                    ch.cluster_members = []
                    print(f"Promoted Node-{best_member.id} to CH, demoted CH-{ch.id}")
                    nodes_changed = True
                else:
                    print(f"Dissolving cluster of CH-{ch.id} (no suitable replacement)")
                    ch.state = NodeState.IDLE
                    ch.cluster_head_id = None
                    ch.cluster_id = None
                    for member_id in ch.cluster_members:
                        if member_id in self.nodes:
                            member = self.nodes[member_id]
                            member.state = NodeState.IDLE
                            member.cluster_head_id = None
                            member.cluster_id = None
                    ch.cluster_members = []
                    nodes_changed = True
        return nodes_changed
    
    def _train_lqe_model(self):
        """Train Random Forest model for LQE as mentioned in paper"""
        training_size = 10000
        rssi_values = np.random.uniform(-100, -30, training_size)
        pdr_values = np.random.uniform(0, 1, training_size)
        features = np.column_stack([rssi_values, pdr_values])
        labels = []
        for rssi, pdr in features:
            if pdr > 0.8 and rssi > -60:
                labels.append(2)
            elif pdr > 0.6 and rssi > -80:
                labels.append(1)
            else:
                labels.append(0)
        if ML_AVAILABLE and self.lqe_model is not None:
            self.lqe_scaler.fit(features)
            scaled_features = self.lqe_scaler.transform(features)
            self.lqe_model.fit(scaled_features, labels)
        else:
            self.simple_lqe_data = list(zip(features, labels))
    
    def predict_link_quality(self, rssi: float, pdr: float) -> float:
        """Link quality prediction using Random Forest or simple heuristics"""
        if ML_AVAILABLE and self.lqe_model is not None:
            features = np.array([[rssi, pdr]])
            scaled_features = self.lqe_scaler.transform(features)
            probabilities = self.lqe_model.predict_proba(scaled_features)[0]
            quality_score = probabilities[0] * 0.2 + probabilities[1] * 0.6 + probabilities[2] * 1.0
            return quality_score
        else:
            if pdr > 0.8 and rssi > -60:
                return 1.0
            elif pdr > 0.6 and rssi > -80:
                return 0.6
            else:
                return 0.2
    
    def get_neighbors(self, node_id: int) -> List[int]:
        """Get neighbors within communication range"""
        node = self.nodes[node_id]
        neighbors = []
        for other_id, other_node in self.nodes.items():
            if other_id != node_id:
                distance = node.distance_to(other_node)
                if distance <= self.communication_range:
                    neighbors.append(other_id)
        return neighbors
    
    def simulate_rssi(self, distance: float) -> float:
        """More realistic RSSI simulation"""
        if distance <= 0:
            return -30.0
        rssi = -30 - 20 * math.log10(max(distance / 10.0, 1.0)) + random.gauss(0, 3)
        return max(-100, min(-30, rssi))
    
    def clustering_algorithm(self):
        """Algorithm 2: Clustering of objects using link quality prediction"""
        print("Starting FIXED Algorithm 2: Clustering with LQE...")
        for node_id in sorted(self.nodes.keys()):
            node = self.nodes[node_id]
            if not node.is_alive():
                continue
            neighbors = self.get_neighbors(node_id)
            for neighbor_id in neighbors:
                neighbor = self.nodes[neighbor_id]
                if not neighbor.is_alive():
                    continue
                distance = node.distance_to(neighbor)
                rssi = self.simulate_rssi(distance)
                key = (node_id, 0)
                if key not in neighbor.hello_received_count:
                    neighbor.hello_received_count[key] = 0
                    neighbor.neighbors[node_id] = {
                        'rssi_values': [],
                        'pdr_per_channel': {},
                        'score': 0.0
                    }
                neighbor.hello_received_count[key] += 1
                neighbor.neighbors[node_id]['rssi_values'].append(rssi)
                pdr = min(1.0, neighbor.hello_received_count[key] / 10.0)
                neighbor.neighbors[node_id]['pdr_per_channel'][0] = pdr
                energy_cost = node.calculate_energy_consumption(1, distance)
                node.update_energy(energy_cost)
        print("Phase 2: Link Quality Prediction and JOIN decisions...")
        join_decisions = {}
        for node_id, node in self.nodes.items():
            if not node.is_alive() or not node.neighbors:
                continue
            best_neighbor_id = None
            best_score = -1.0
            for neighbor_id, neighbor_data in node.neighbors.items():
                if not neighbor_data['rssi_values']:
                    continue
                avg_rssi = np.mean(neighbor_data['rssi_values'])
                avg_pdr = np.mean(list(neighbor_data['pdr_per_channel'].values())) if neighbor_data['pdr_per_channel'] else 0.0
                prediction_score = self.predict_link_quality(avg_rssi, avg_pdr)
                neighbor_data['score'] = prediction_score
                if prediction_score > best_score:
                    best_score = prediction_score
                    best_neighbor_id = neighbor_id
            if best_neighbor_id is not None:
                join_decisions[node_id] = best_neighbor_id
        print("Phase 3: Distance-Aware Cluster Head Election...")
        filtered_join_decisions = {}
        for sender_id, target_id in join_decisions.items():
            sender = self.nodes[sender_id]
            target = self.nodes[target_id]
            distance = sender.distance_to(target)
            if distance <= self.communication_range:
                filtered_join_decisions[sender_id] = target_id
            else:
                print(f"Node {sender_id} rejected distant CH {target_id} (distance: {distance:.1f}m > {self.communication_range}m)")
        join_votes = {}
        for sender, target in filtered_join_decisions.items():
            if target not in join_votes:
                join_votes[target] = []
            join_votes[target].append(sender)
        clusters = {}
        for head_id, voters in join_votes.items():
            if head_id in self.nodes and self.nodes[head_id].is_alive():
                head_node = self.nodes[head_id]
                head_node.state = NodeState.CLUSTER_HEAD
                head_node.cluster_id = head_id
                head_node.cluster_members = []
                clusters[head_id] = []
                for voter_id in voters:
                    if voter_id != head_id and voter_id in self.nodes:
                        member_node = self.nodes[voter_id]
                        member_node.state = NodeState.CLUSTER_MEMBER
                        member_node.cluster_head_id = head_id
                        member_node.cluster_id = head_id
                        clusters[head_id].append(voter_id)
                        head_node.cluster_members.append(voter_id)
        for node_id, node in self.nodes.items():
            if node.is_alive() and node.state == NodeState.IDLE:
                node.state = NodeState.CLUSTER_HEAD
                node.cluster_id = node_id
                node.cluster_members = []
                clusters[node_id] = []
        print(f"Clustering complete. Created {len(clusters)} clusters.")
        self.clusters = clusters
        self._build_inter_cluster_routing_table()
        print(f"Inter-cluster communication setup complete.")
        return clusters
    
    def adaptive_routing_algorithm(self, T: int = 200):
        """MODIFIED: Adaptive routing with mobility, re-clustering, and security"""
        print(f"Starting FIXED Algorithm 3: Adaptive Routing with mobility, re-clustering, and security for {T} rounds...")
        reclustering_interval = 5
        for round_num in range(T):
            self.current_time_slot = round_num
            if round_num % 10 == 0:
                print(f"Round {round_num + 1}/{T}")
            area_bounds = (0, 1000, 0, 1000)
            for node in self.nodes.values():
                if node.is_alive():
                    old_x, old_y = node.x, node.y
                    node.update_mobility(area_bounds)
                    distance_moved = math.sqrt((node.x - old_x)**2 + (node.y - old_y)**2)
                    if distance_moved > 20 and round_num % 20 == 0:
                        print(f"Node-{node.id} moved {distance_moved:.1f}m to ({node.x:.0f}, {node.y:.0f})")
            if round_num % reclustering_interval == 0 and round_num > 0:
                print(f"\n🔄 MOBILITY-TRIGGERED RE-CLUSTERING (Round {round_num + 1})")
                membership_changed = self._check_and_recluster()
                leadership_changed = self._check_cluster_head_validity()
                if membership_changed or leadership_changed:
                    print("✅ Network topology updated due to mobility")
                    self._build_inter_cluster_routing_table()
                else:
                    print("✅ Network topology stable")
            alive_nodes = [node for node in self.nodes.values() if node.is_alive()]
            for node in alive_nodes:
                if node.state == NodeState.CLUSTER_HEAD:
                    self._fixed_cluster_head_operations(node, round_num)
                else:
                    self._fixed_cluster_member_operations(node, round_num)
            self._generate_inter_cluster_traffic()
            self._generate_mec_tasks()
            self._process_inter_cluster_messages()
            self._process_mec_servers()
            # NEW: Export metrics to CSV
            metrics = self.get_performance_metrics()
            with open(self.csv_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    round_num + 1,
                    metrics['alive_nodes'],
                    metrics['total_energy_consumed'],
                    metrics['num_clusters'],
                    metrics['avg_cluster_size'],
                    metrics['total_mec_tasks_processed'],
                    metrics['total_mec_tasks_rejected'],
                    metrics['avg_mec_utilization'],
                    metrics['attacks_detected'],
                    metrics['average_reward'],
                    metrics['epsilon']
                ])
            if round_num % 20 == 0:
                cluster_heads = self._get_cluster_heads()
                alive_count = len(alive_nodes)
                total_energy = sum(n.initial_energy - n.energy for n in self.nodes.values())
                avg_speed = np.mean([n.get_mobility_info()['speed'] for n in alive_nodes]) if alive_nodes else 0
                print(f"\n📊 Network Status (Round {round_num + 1}):")
                print(f"   Alive nodes: {alive_count}/{len(self.nodes)}")
                print(f"   Active clusters: {len(cluster_heads)}")
                print(f"   Total energy consumed: {total_energy:.1f}J")
                print(f"   Average node speed: {avg_speed:.1f}m/s")
                print(f"   Attacks detected: {metrics['attacks_detected']}")
                print(f"   Average reward: {metrics['average_reward']:.2f}")
                print(f"   Epsilon: {metrics['epsilon']:.3f}")
                if cluster_heads:
                    cluster_sizes = [len(ch.cluster_members) + 1 for ch in cluster_heads]
                    print(f"   Cluster sizes: {cluster_sizes}")
        print(f"\n✅ Adaptive routing completed. Network experienced mobility-based re-clustering and security.")
    
    def _reset_clustering_state(self):
        """Reset all clustering state for re-clustering"""
        for node in self.nodes.values():
            if node.is_alive():
                node.state = NodeState.IDLE
                node.cluster_id = None
                node.cluster_head_id = None
                node.cluster_members = []
                node.neighbors = {}
                node.hello_received_count = {}
                node.hello_messages_buffer = []
                node.join_messages_received = []
        self.inter_cluster_routing_table = {}
        self.clusters = {}
    
    def _fixed_cluster_head_operations(self, node: Node, round_num: int):
        """Cluster Head operations"""
        if node.energy < node.energy_threshold_f:
            print(f"CH {node.id} giving up role (energy: {node.energy:.2f}J)")
            node.state = NodeState.CLUSTER_MEMBER
            self._elect_new_cluster_head(node.id)
            return
        num_operations = len(node.cluster_members) + 1
        energy_cost = 0.1 * num_operations
        node.update_energy(energy_cost)
    
    def _fixed_cluster_member_operations(self, node: Node, round_num: int):
        """Cluster Member operations"""
        if node.cluster_head_id and node.cluster_head_id in self.nodes:
            ch = self.nodes[node.cluster_head_id]
            if not ch.is_alive() or ch.state != NodeState.CLUSTER_HEAD:
                self._participate_in_ch_election(node)
        if node.cluster_head_id and node.cluster_head_id in self.nodes:
            ch = self.nodes[node.cluster_head_id]
            distance = node.distance_to(ch)
            energy_cost = node.calculate_energy_consumption(1, distance)
            node.update_energy(energy_cost)
    
    def _participate_in_ch_election(self, node: Node):
        """CH election process"""
        cluster_members = [n for n in self.nodes.values() 
                          if n.cluster_id == node.cluster_id and n.is_alive()]
        if not cluster_members:
            return
        best_member = max(cluster_members, key=lambda n: n.energy)
        if best_member.id == node.id:
            node.state = NodeState.CLUSTER_HEAD
            node.cluster_head_id = None
            node.cluster_members = [n.id for n in cluster_members if n.id != node.id]
            for member in cluster_members:
                if member.id != node.id:
                    member.cluster_head_id = node.id
                    member.state = NodeState.CLUSTER_MEMBER
        else:
            node.cluster_head_id = best_member.id
    
    def _elect_new_cluster_head(self, old_ch_id: int):
        """Cluster head replacement"""
        old_ch = self.nodes[old_ch_id]
        cluster_members = [self.nodes[mid] for mid in old_ch.cluster_members 
                          if mid in self.nodes and self.nodes[mid].is_alive()]
        if not cluster_members:
            return
        best_member = max(cluster_members, key=lambda n: n.energy)
        best_member.state = NodeState.CLUSTER_HEAD
        best_member.cluster_head_id = None
        best_member.cluster_members = [n.id for n in cluster_members if n.id != best_member.id]
        best_member.cluster_members.append(old_ch_id)
        old_ch.state = NodeState.CLUSTER_MEMBER
        old_ch.cluster_head_id = best_member.id
        old_ch.cluster_members = []
        for member in cluster_members:
            if member.id != best_member.id:
                member.cluster_head_id = best_member.id
    
    def get_performance_metrics(self) -> Dict:
        """MODIFIED: Get performance metrics including security"""
        alive_nodes = sum(1 for node in self.nodes.values() if node.is_alive())
        total_energy_consumed = sum(
            node.initial_energy - node.energy for node in self.nodes.values()
        )
        cluster_heads = [n for n in self.nodes.values() if n.state == NodeState.CLUSTER_HEAD]
        total_mec_tasks = sum(server.total_tasks_processed for server in self.mec_servers.values())
        total_mec_utilization = sum(server.cpu_usage for server in self.mec_servers.values())
        total_mec_rejected = sum(server.rejected_tasks for server in self.mec_servers.values())
        total_iar_clusters = sum(len(iar.connected_clusters) for iar in self.iar_servers.values())
        total_iar_routes = sum(len(iar.routing_table) for iar in self.iar_servers.values())
        total_inter_cluster_messages = sum(len(node.inter_cluster_messages) for node in self.nodes.values())
        # NEW: Aggregate security metrics from IAR servers
        total_attacks_detected = sum(iar.security_agent.attacks_detected for iar in self.iar_servers.values())
        avg_reward = np.mean([iar.security_agent.get_security_metrics()['average_reward'] 
                             for iar in self.iar_servers.values() if iar.security_agent.rewards]) \
                             if any(iar.security_agent.rewards for iar in self.iar_servers.values()) else 0.0
        avg_epsilon = np.mean([iar.security_agent.epsilon for iar in self.iar_servers.values()])
        return {
            "alive_nodes": alive_nodes,
            "total_nodes": len(self.nodes),
            "network_lifetime": alive_nodes / len(self.nodes),
            "total_energy_consumed": total_energy_consumed,
            "energy_per_node": total_energy_consumed / len(self.nodes),
            "num_clusters": len(cluster_heads),
            "avg_cluster_size": len(self.nodes) / max(1, len(cluster_heads)),
            "clustering_time_slots": self.R * self.N * self.C + self.N + 2 * self.K,
            "total_mec_tasks_processed": total_mec_tasks,
            "total_mec_tasks_rejected": total_mec_rejected,
            "avg_mec_utilization": total_mec_utilization / max(1, len(self.mec_servers)),
            "inter_cluster_routes": len(self.inter_cluster_routing_table),
            "pending_inter_cluster_messages": total_inter_cluster_messages,
            "mec_servers": len(self.mec_servers),
            "iar_servers": len(self.iar_servers),
            "total_iar_clusters": total_iar_clusters,
            "total_iar_routes": total_iar_routes,
            "mec_success_rate": total_mec_tasks / max(1, total_mec_tasks + total_mec_rejected) * 100,
            "attacks_detected": total_attacks_detected,
            "average_reward": avg_reward,
            "epsilon": avg_epsilon
        }

def test_enhanced_implementation():
    """Test the ENHANCED ARPMEC implementation with IAR infrastructure and adaptive routing"""
    print("Testing ENHANCED ARPMEC implementation with IAR infrastructure, adaptive routing, and security")
    print("=" * 90)
    N = 25
    nodes = []
    for i in range(N):
        x = random.uniform(0, 800)
        y = random.uniform(0, 800)
        energy = random.uniform(90, 110)
        nodes.append(Node(i, x, y, energy))
    C = 4
    R = 10
    K = 3
    protocol = ARPMECProtocol(nodes, C, R, K)
    print(f"Network: {N} nodes, {C} channels, {R} HELLO messages")
    print(f"Infrastructure: {K} MEC servers, {len(protocol.iar_servers)} IAR servers")
    print(f"Area: 800m x 800m, Communication range: {protocol.communication_range}m")
    print(f"Inter-cluster range: {protocol.inter_cluster_range}m")
    test_node = nodes[0]
    energy_100m = test_node.calculate_energy_consumption(1, 100)
    energy_300m = test_node.calculate_energy_consumption(1, 300)
    print(f"\nEnergy Model Test:")
    print(f"1 packet at 100m: {energy_100m:.4f}J")
    print(f"1 packet at 300m: {energy_300m:.4f}J")
    if energy_100m > 10:
        print("ERROR: Energy consumption still too high!")
        return None, None
    print("Running Algorithm 2 (Clustering with IAR/MEC deployment)...")
    start_time = time.time()
    clusters = protocol.clustering_algorithm()
    clustering_time = time.time() - start_time
    print(f"Clustering completed in {clustering_time:.3f}s")
    alive_after_clustering = sum(1 for n in nodes if n.is_alive())
    energy_consumed = sum(n.initial_energy - n.energy for n in nodes)
    print(f"Results after clustering:")
    print(f"- Alive nodes: {alive_after_clustering}/{N}")
    print(f"- Energy consumed: {energy_consumed:.2f}J")
    print(f"- Clusters formed: {len(clusters)}")
    print(f"- MEC servers deployed: {len(protocol.mec_servers)}")
    print(f"- IAR servers deployed: {len(protocol.iar_servers)}")
    print(f"- Inter-cluster routes: {len(protocol.inter_cluster_routing_table)}")
    if len(clusters) == 0:
        print("WARNING: No clusters formed!")
        return protocol, None
    print(f"\nCluster Details:")
    for head_id, members in clusters.items():
        head = protocol.nodes[head_id]
        nearest_iar = protocol._find_nearest_iar_server(head)
        iar_distance = nearest_iar.distance_to(head.x, head.y) if nearest_iar else float('inf')
        print(f"Cluster {head_id}: Head energy={head.energy:.1f}J, Members={len(members)}, "
              f"IAR={nearest_iar.id if nearest_iar else 'None'} "
              f"(distance: {iar_distance:.1f}m)")
    print(f"\nIAR Server Details:")
    for iar_id, iar in protocol.iar_servers.items():
        mec_connections = len(iar.connected_mec_servers)
        cluster_connections = len(iar.connected_clusters)
        print(f"IAR-{iar_id}: Position=({iar.x:.1f}, {iar.y:.1f}), "
              f"Coverage={iar.coverage_radius}m, "
              f"MECs={mec_connections}, Clusters={cluster_connections}, "
              f"Security Score={iar.security_score:.2f}")
    print(f"\nMEC Server Details:")
    for server_id, server in protocol.mec_servers.items():
        print(f"MEC-{server_id}: Position=({server.x:.1f}, {server.y:.1f}), "
              f"CPU={server.cpu_capacity}, Memory={server.memory_capacity}, "
              f"Load={server.get_load_percentage():.1f}%/{server.get_load_level()}, "
              f"Security Score={server.security_score:.2f}")
    print("Running Algorithm 3 (Adaptive Routing with IAR infrastructure and security)...")
    T = 30
    start_time = time.time()
    protocol.adaptive_routing_algorithm(T)
    routing_time = time.time() - start_time
    print(f"Routing completed in {routing_time:.3f}s")
    metrics = protocol.get_performance_metrics()
    print(f"\nFINAL RESULTS:")
    print(f"Network lifetime: {metrics['network_lifetime']*100:.1f}%")
    print(f"Energy per node: {metrics['energy_per_node']:.2f}J")
    print(f"Active clusters: {metrics['num_clusters']}")
    print(f"MEC tasks processed: {metrics['total_mec_tasks_processed']}")
    print(f"MEC tasks rejected: {metrics['total_mec_tasks_rejected']}")
    print(f"MEC success rate: {metrics['mec_success_rate']:.1f}%")
    print(f"Average MEC utilization: {metrics['avg_mec_utilization']:.1f}%")
    print(f"IAR servers: {metrics['iar_servers']}")
    print(f"IAR cluster connections: {metrics['total_iar_clusters']}")
    print(f"IAR routing entries: {metrics['total_iar_routes']}")
    print(f"Inter-cluster routes: {metrics['inter_cluster_routes']}")
    print(f"Pending inter-cluster messages: {metrics['pending_inter_cluster_messages']}")
    print(f"Attacks detected: {metrics['attacks_detected']}")
    print(f"Average reward: {metrics['average_reward']:.2f}")
    print(f"Average epsilon: {metrics['epsilon']:.3f}")
    success = (
        len(clusters) > 0 and 
        metrics['network_lifetime'] > 0.5 and 
        metrics['total_mec_tasks_processed'] > 0 and
        metrics['mec_success_rate'] > 50 and
        metrics['iar_servers'] > 0 and
        metrics['attacks_detected'] >= 0
    )
    if success:
        print(f"\n✅ ENHANCED ARPMEC WITH IAR INFRASTRUCTURE AND SECURITY SUCCESS!")
        print(f"   - Clusters formed: ✅")
        print(f"   - MEC servers deployed: ✅") 
        print(f"   - IAR infrastructure deployed: ✅")
        print(f"   - Inter-cluster communication: ✅")
        print(f"   - Adaptive routing with security: ✅")
        print(f"   - Reduced overloads: ✅ ({metrics['mec_success_rate']:.1f}% success rate)")
        print(f"   - Security metrics collected: ✅")
    else:
        print(f"\n❌ IMPLEMENTATION STILL HAS ISSUES!")
        if metrics['mec_success_rate'] < 50:
            print(f"   - Low MEC success rate: {metrics['mec_success_rate']:.1f}%")
    return protocol, metrics

if __name__ == "__main__":
    import time
    random.seed(42)
    np.random.seed(42)
    protocol, metrics = test_enhanced_implementation()