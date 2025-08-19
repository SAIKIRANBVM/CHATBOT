"""Robust connection manager for all external services."""
import time
import logging
from typing import Dict, Any, Optional, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
import threading
from contextlib import contextmanager

logger = logging.getLogger(__name__)


@dataclass
class ConnectionHealth:
    """Health status of a connection."""
    service_name: str
    status: str  # 'healthy', 'unhealthy', 'degraded', 'unknown'
    last_check: datetime
    response_time_ms: float
    error_message: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class ConnectionManager:
    """Manages and monitors connections to external services."""
    
    def __init__(self, check_interval: int = 30):
        """Initialize connection manager.
        
        Args:
            check_interval: Health check interval in seconds
        """
        self.check_interval = check_interval
        self.connections: Dict[str, Any] = {}
        self.health_status: Dict[str, ConnectionHealth] = {}
        self.health_checks: Dict[str, Callable] = {}
        self.reconnect_callbacks: Dict[str, Callable] = {}
        self._monitoring = False
        self._monitor_thread: Optional[threading.Thread] = None
        
        logger.info("Initialized ConnectionManager")
    
    def register_service(
        self, 
        name: str, 
        connection_obj: Any,
        health_check_func: Callable[[], bool],
        reconnect_func: Optional[Callable[[], Any]] = None
    ) -> None:
        """Register a service for monitoring.
        
        Args:
            name: Service name
            connection_obj: Connection object
            health_check_func: Function that returns True if healthy
            reconnect_func: Function to reconnect if needed
        """
        self.connections[name] = connection_obj
        self.health_checks[name] = health_check_func
        if reconnect_func:
            self.reconnect_callbacks[name] = reconnect_func
        
        # Initial health check
        self._check_service_health(name)
        
        logger.info(f"Registered service: {name}")
    
    def get_connection(self, service_name: str) -> Any:
        """Get connection object for service.
        
        Args:
            service_name: Name of the service
            
        Returns:
            Connection object
            
        Raises:
            ConnectionError: If service is not healthy
        """
        if service_name not in self.connections:
            raise ConnectionError(f"Service {service_name} not registered")
        
        health = self.health_status.get(service_name)
        if health and health.status == 'unhealthy':
            # Try to reconnect
            if service_name in self.reconnect_callbacks:
                logger.info(f"Attempting to reconnect to {service_name}")
                try:
                    new_connection = self.reconnect_callbacks[service_name]()
                    self.connections[service_name] = new_connection
                    self._check_service_health(service_name)
                except Exception as e:
                    logger.error(f"Failed to reconnect to {service_name}: {e}")
                    raise ConnectionError(f"Service {service_name} is unhealthy and reconnection failed")
        
        return self.connections[service_name]
    
    def check_all_health(self) -> Dict[str, ConnectionHealth]:
        """Check health of all registered services.
        
        Returns:
            Dictionary of service health status
        """
        for service_name in self.connections:
            self._check_service_health(service_name)
        
        return self.health_status.copy()
    
    def get_health_summary(self) -> Dict[str, Any]:
        """Get overall health summary.
        
        Returns:
            Summary of all service health
        """
        total_services = len(self.connections)
        healthy_services = sum(1 for h in self.health_status.values() if h.status == 'healthy')
        
        return {
            'total_services': total_services,
            'healthy_services': healthy_services,
            'unhealthy_services': total_services - healthy_services,
            'overall_status': 'healthy' if healthy_services == total_services else 'degraded',
            'services': {name: {
                'status': health.status,
                'last_check': health.last_check.isoformat(),
                'response_time_ms': health.response_time_ms,
                'error': health.error_message
            } for name, health in self.health_status.items()},
            'timestamp': datetime.utcnow().isoformat()
        }
    
    def is_service_healthy(self, service_name: str) -> bool:
        """Check if a specific service is healthy.
        
        Args:
            service_name: Name of the service to check
            
        Returns:
            True if service is healthy, False otherwise
        """
        if service_name not in self.connections:
            logger.warning(f"Service {service_name} not registered")
            return False
        
        # Check current health status
        health = self.health_status.get(service_name)
        if not health:
            # No health status yet, perform check
            self._check_service_health(service_name)
            health = self.health_status.get(service_name)
        
        return health is not None and health.status == 'healthy'
    
    def start_monitoring(self) -> None:
        """Start background health monitoring."""
        if self._monitoring:
            logger.warning("Monitoring already started")
            return
        
        self._monitoring = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        
        logger.info("Started connection monitoring")
    
    def stop_monitoring(self) -> None:
        """Stop background health monitoring."""
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)
        
        logger.info("Stopped connection monitoring")
    
    @contextmanager
    def get_healthy_connection(self, service_name: str):
        """Context manager for getting healthy connection.
        
        Args:
            service_name: Name of the service
            
        Yields:
            Connection object
            
        Raises:
            ConnectionError: If service is not healthy
        """
        connection = self.get_connection(service_name)
        try:
            yield connection
        except Exception as e:
            # Mark service as potentially unhealthy
            logger.warning(f"Error using {service_name} connection: {e}")
            self._check_service_health(service_name)
            raise
    
    def _check_service_health(self, service_name: str) -> None:
        """Check health of specific service."""
        if service_name not in self.health_checks:
            return
        
        start_time = time.time()
        
        try:
            # Run health check
            is_healthy = self.health_checks[service_name]()
            response_time = (time.time() - start_time) * 1000  # ms
            
            self.health_status[service_name] = ConnectionHealth(
                service_name=service_name,
                status='healthy' if is_healthy else 'unhealthy',
                last_check=datetime.utcnow(),
                response_time_ms=response_time
            )
            
        except Exception as e:
            response_time = (time.time() - start_time) * 1000  # ms
            
            self.health_status[service_name] = ConnectionHealth(
                service_name=service_name,
                status='unhealthy',
                last_check=datetime.utcnow(),
                response_time_ms=response_time,
                error_message=str(e)
            )
            
            logger.error(f"Health check failed for {service_name}: {e}")
    
    def _monitor_loop(self) -> None:
        """Background monitoring loop."""
        while self._monitoring:
            try:
                self.check_all_health()
                time.sleep(self.check_interval)
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                time.sleep(5)  # Short delay before retry


def create_milvus_health_check(milvus_client):
    """Create health check function for Milvus."""
    def health_check():
        try:
            # Simple ping operation
            from pymilvus import utility
            collections = utility.list_collections()
            return True
        except Exception:
            return False
    
    return health_check


def create_redis_health_check(redis_client):
    """Create health check function for Redis."""
    def health_check():
        try:
            return redis_client.ping()
        except Exception:
            return False
    
    return health_check


def create_milvus_reconnect(host: str, port: str):
    """Create reconnect function for Milvus."""
    def reconnect():
        from pymilvus import connections
        connections.disconnect("default")
        connections.connect("default", host=host, port=port)
        return True  # Return success indicator
    
    return reconnect


def create_redis_reconnect(host: str, port: int, db: int, password: str = ""):
    """Create reconnect function for Redis."""
    def reconnect():
        import redis
        return redis.Redis(
            host=host,
            port=port,
            db=db,
            password=password if password else None,
            decode_responses=True,
            socket_timeout=5,
            socket_connect_timeout=5,
            retry_on_timeout=True,
            health_check_interval=30
        )
    
    return reconnect


# Global connection manager instance
connection_manager = ConnectionManager()


def initialize_connections():
    """Initialize all service connections with health monitoring."""
    from ..config.settings import settings
    
    try:
        # Initialize Milvus
        from pymilvus import connections, utility
        
        def connect_milvus():
            # Try localhost first if not already specified
            hosts_to_try = []
            if settings.milvus_host == "localhost":
                hosts_to_try = [("localhost", "19530")]
            else:
                hosts_to_try = [
                    (settings.milvus_host, settings.milvus_port),
                    ("localhost", "19530")  # Fallback
                ]
            
            for host, port in hosts_to_try:
                try:
                    connections.connect("default", host=host, port=port)
                    if host != settings.milvus_host or port != settings.milvus_port:
                        logger.info(f"Connected to Milvus at {host}:{port} (fallback)")
                    else:
                        logger.info(f"Connected to Milvus at {host}:{port}")
                    return True
                except Exception as e:
                    if host == hosts_to_try[-1][0]:  # Last attempt
                        logger.error(f"Failed to connect to Milvus at {host}:{port}: {e}")
                        raise e
                    else:
                        logger.warning(f"Failed to connect to Milvus at {host}:{port}: {e}")
                        if len(hosts_to_try) > 1:
                            logger.info(f"Trying fallback to localhost:19530...")
            
            return False
            
        # Test connection
        milvus_connected = False
        try:
            connect_milvus()
            milvus_connected = True
        except Exception as conn_e:
            logger.error(f"Failed to connect to Milvus: {conn_e}")
        
        # Register service regardless of connection status
        connection_manager.register_service(
            "milvus",
            milvus_connected,  # Connection status indicator
            create_milvus_health_check(connections),
            create_milvus_reconnect(settings.milvus_host, settings.milvus_port)
        )
        
        if milvus_connected:
            logger.info("Milvus connection registered and connected")
        else:
            logger.warning("Milvus service registered but not connected (will retry)")
        
    except Exception as e:
        logger.error(f"Failed to initialize Milvus service registration: {e}")
        # Still try to register with null connection
        try:
            connection_manager.register_service(
                "milvus",
                False,  # Not connected
                lambda: False,  # Always return unhealthy
                create_milvus_reconnect(settings.milvus_host, settings.milvus_port)
            )
            logger.warning("Milvus service registered as disconnected")
        except Exception as reg_e:
            logger.error(f"Failed to register Milvus service: {reg_e}")
    
    try:
        # Initialize Redis
        import redis
        redis_client = redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=settings.redis_password if settings.redis_password else None,
            decode_responses=True,
            socket_timeout=5,
            socket_connect_timeout=5,
            retry_on_timeout=True,
            health_check_interval=30
        )
        
        connection_manager.register_service(
            "redis",
            redis_client,
            create_redis_health_check(redis_client),
            create_redis_reconnect(
                settings.redis_host, 
                settings.redis_port, 
                settings.redis_db, 
                settings.redis_password
            )
        )
        
        logger.info("Redis connection registered")
        
    except Exception as e:
        logger.error(f"Failed to initialize Redis: {e}")
    
    # Start monitoring
    connection_manager.start_monitoring()
    
    logger.info("All connections initialized and monitoring started") 