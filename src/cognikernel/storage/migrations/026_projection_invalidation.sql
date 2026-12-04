-- Cached weights depend on both the event rows and the project import graph.
DELETE FROM state_projections;

CREATE TRIGGER projection_events_insert AFTER INSERT ON events
BEGIN
    UPDATE state_projections SET event_id_high_water = -1
    WHERE project_id = NEW.project_id AND event_id_high_water != -1;
END;

CREATE TRIGGER projection_events_update AFTER UPDATE ON events
BEGIN
    UPDATE state_projections SET event_id_high_water = -1
    WHERE project_id IN (OLD.project_id, NEW.project_id) AND event_id_high_water != -1;
END;

CREATE TRIGGER projection_events_delete AFTER DELETE ON events
BEGIN
    UPDATE state_projections SET event_id_high_water = -1
    WHERE project_id = OLD.project_id AND event_id_high_water != -1;
END;

CREATE TRIGGER projection_edges_insert AFTER INSERT ON symbol_edges
BEGIN
    UPDATE state_projections SET event_id_high_water = -1
    WHERE project_id = NEW.project_id AND event_id_high_water != -1;
END;

CREATE TRIGGER projection_edges_update AFTER UPDATE ON symbol_edges
BEGIN
    UPDATE state_projections SET event_id_high_water = -1
    WHERE project_id IN (OLD.project_id, NEW.project_id) AND event_id_high_water != -1;
END;

CREATE TRIGGER projection_edges_delete AFTER DELETE ON symbol_edges
BEGIN
    UPDATE state_projections SET event_id_high_water = -1
    WHERE project_id = OLD.project_id AND event_id_high_water != -1;
END;
