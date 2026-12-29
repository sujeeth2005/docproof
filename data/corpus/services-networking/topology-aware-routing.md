# Topology Aware Routing

You can enable _topology aware routing_ in one of two ways:

* The `spec.trafficDistribution` field (recommended).
* The `service.kubernetes.io/topology-mode`
  annotation (legacy).

## Why use topology aware routing?
Kubernetes clusters are often deployed in multi-zone environments.
Topology aware routing provides a mechanism to help keep traffic close to
where it originated. When calculating the endpoints for a Service, the EndpointSlice controller considers the location
(zone and node) of each endpoint and populates the `hints` field to indicate
which zone (or node) should consume it. The service proxy (for example,
kube-proxy) then uses
those hints to influence how traffic is routed, favoring topologically closer
endpoints.

## How it works

Topology aware routing is implemented by two cluster components working together.
This is true regardless of which mechanism you use to configure it (the
`trafficDistribution` field or the `topology-mode` annotation); the mechanism
only changes how the hints are decided.

### EndpointSlice controller
The EndpointSlice controller is responsible for setting hints on EndpointSlices.
Based on the location of each endpoint (its zone and node) and the routing
preference in effect, the controller populates a `hints` field on each endpoint
indicating which zone (or node) it should serve.

The following example shows what an EndpointSlice looks like when hints have
been populated:

```yaml
apiVersion: discovery.k8s.io/v1
kind: EndpointSlice
metadata:
  name: example-hints
  labels:
    kubernetes.io/service-name: example-svc
addressType: IPv4
ports:
  - name: http
    protocol: TCP
    port: 80
endpoints:
  - addresses:
      - "10.1.2.3"
    conditions:
      ready: true
    hostname: pod-1
    nodeName: node-1
    zone: zone-a
    hints:
      forZones:
        - name: "zone-a"
      forNodes:
        - name: "node-1"
```

### Service proxy
The service proxy filters the endpoints it routes to based on the hints set by
the EndpointSlice controller. In most cases, this means that, for Services using
topology aware routing, the service proxy is able to route traffic to endpoints
that are topologically close, for example in the same zone. When no suitable
local endpoints are available, the service proxy falls back to routing across
the wider cluster.

## Using topology aware routing

There are two ways to express a topology-aware routing preference for a Service:

* The `spec.trafficDistribution` field is the
  recommended approach.
* The `service.kubernetes.io/topology-mode`
  annotation is the legacy approach.

If the `service.kubernetes.io/topology-mode` annotation is set to `Auto`, it
takes precedence over `trafficDistribution`.

### The trafficDistribution field
Set the `spec.trafficDistribution` field on a
Service to express a preference for how
traffic should be routed, for example
`PreferSameZone` to prefer endpoints in the client's zone, or `PreferSameNode` to
prefer endpoints on the client's node.

For more details and comparison with the topology-mode annotation method, see
Traffic distribution control.

### The topology-mode annotation
The `service.kubernetes.io/topology-mode`
annotation is the legacy way to enable topology aware routing. Its only
supported value is `Auto`. If the annotation is set to `Auto`, it takes
precedence over `trafficDistribution`.

Setting the annotation to `Auto` enables an older heuristic: the EndpointSlice
controller allocates endpoints to each zone in proportion to that zone's share
of the total allocatable CPU, and sets `forZones` hints on endpoints
accordingly.

The topology-mode annotation has several limitations:

* **Requires enough endpoints per zone.** It works only with
  roughly 3 or more endpoints per zone. With fewer endpoints than zones, or no
  balanced allocation, it sets no hints and the service proxy routes
  cluster-wide.

* **Assumes traffic tracks zone capacity.** It assumes traffic is roughly
  proportional to each zone's allocatable CPU. Traffic concentrated in one zone
  can overload that zone's endpoints.

* **May not work well with autoscaling.** For example, if a lot of traffic
  originates from a single zone, only the endpoints allocated to that zone
  handle that traffic. That could result in either a
  HorizontalPodAutoscaler
  not picking up on this event, or newly added Pods starting in a different
  zone.

* **Sensitive to node information.** No hints are set if **any** node lacks the
  `topology.kubernetes.io/zone` label or an allocatable CPU value. Not-ready
  nodes, control plane nodes, and Pod
  tolerations are ignored
  when computing proportions, which can skew results.

* **Falls back during transitions.** During changes such as adding a zone, the
  service proxy may route across all zones until hints are populated.

## What's next

* Follow the Connecting Applications with Services
  tutorial.
* Read more about the `trafficDistribution`
  field in the Service documentation.
